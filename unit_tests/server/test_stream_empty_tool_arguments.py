import json

import pytest

from lightllm.server.api_models import Tool
from lightllm.server.function_call_parser import FunctionCallParser


@pytest.mark.parametrize(
    "parser_name,openers,field",
    [
        ("qwen25", ("<tool_call>", "<tool_call>"), "arguments"),
        ("llama3", ("<|python_tag|>", ";"), "parameters"),
    ],
)
@pytest.mark.parametrize("second_args", [{}, {"count": 2}])
def test_empty_arguments_do_not_block_the_next_call(parser_name, openers, field, second_args):
    parser = FunctionCallParser([Tool(function={"name": "ping"})], parser_name)

    for index, (opener, arguments) in enumerate(zip(openers, [{}, second_args])):
        _, names = parser.parse_stream_chunk(opener + '{"name":"ping",')
        assert [(c.tool_index, c.name, c.parameters) for c in names] == [(index, "ping", "")]

        # The opening brace alone also parses as {}, but must not finish the call.
        _, pending = parser.parse_stream_chunk(f'"{field}":{{')
        assert not pending

        _, calls = parser.parse_stream_chunk(json.dumps(arguments)[1:] + "}")
        assert [(c.tool_index, c.name, json.loads(c.parameters)) for c in calls] == [(index, None, arguments)]
        if parser_name == "qwen25":
            parser.parse_stream_chunk("</tool_call>")
