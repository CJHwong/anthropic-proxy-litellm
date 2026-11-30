import json
import os
import socket
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class ChatCompatibilityTest(unittest.TestCase):
    def test_chat_only_backend(self):
        os.environ['LITELLM_TELEMETRY'] = 'False'

        class Backend(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get('content-length', '0'))
                self.rfile.read(length)
                result = {
                    'id': 'chatcmpl-local',
                    'object': 'chat.completion',
                    'created': 1,
                    'model': 'local',
                    'choices': [
                        {
                            'index': 0,
                            'message': {'role': 'assistant', 'content': 'local integration passed'},
                            'finish_reason': 'stop',
                        }
                    ],
                    'usage': {'prompt_tokens': 1, 'completion_tokens': 3, 'total_tokens': 4},
                }
                if self.path.endswith('/responses'):
                    self.send_error(404)
                    return
                payload = json.dumps(result).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                pass

        backend = ThreadingHTTPServer(('127.0.0.1', 0), Backend)
        threading.Thread(target=backend.serve_forever, daemon=True).start()
        self.addCleanup(backend.server_close)
        self.addCleanup(backend.shutdown)
        probe = socket.socket()
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
        probe.close()
        from anthropic_proxy_litellm import LiteLLMProxy

        settings = [
            {
                'model_name': 'local-test',
                'litellm_params': {
                    'model': 'openai/local',
                    'api_base': f'http://127.0.0.1:{backend.server_port}/v1',
                    'api_key': 'local-only',
                },
            }
        ]
        with LiteLLMProxy(model_list=settings, model='local-test', port=port) as proxy:
            options = proxy.options(max_turns=1)
            assert options.model == 'local-test' and options.max_turns == 1
            payload = json.dumps(
                {'model': 'local-test', 'max_tokens': 16, 'messages': [{'role': 'user', 'content': 'test'}]}
            ).encode()
            request = urllib.request.Request(
                f'http://127.0.0.1:{port}/v1/messages',
                data=payload,
                headers={'content-type': 'application/json', 'anthropic-version': '2023-06-01'},
                method='POST',
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                result = json.load(response)
            assert result.get('content') and result['content'][0]['text'] == 'local integration passed', result
            print('PASS Anthropic request through proxy to local backend')


if __name__ == '__main__':
    unittest.main()
