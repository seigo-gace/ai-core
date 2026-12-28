"""Real loopback slot observations; no Docker or physical model actions."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from runtime.model_gate import AdmissionError, Coordinator, ExistingContainerDriver


class SlotHttpFramingTests(unittest.TestCase):
    def setUp(self):
        self.state={'mode':'length','reads':0}
        state=self.state
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*_): pass
            def do_GET(self):
                if self.path!='/slots':
                    self.send_error(404)
                    return
                state['reads']+=1
                raw=b'[{"is_processing":false}]'
                mode=state['mode']
                self.send_response(200)
                self.send_header('Content-Type','application/json')
                if mode=='length':
                    self.send_header('Content-Length',str(len(raw)))
                elif mode=='signed-length':
                    self.send_header('Content-Length','+'+str(len(raw)))
                elif mode in ('duplicate-length','duplicate-conflict'):
                    self.send_header('Content-Length',str(len(raw)))
                    self.send_header('Content-Length',str(len(raw)+(1 if mode=='duplicate-conflict' else 0)))
                elif mode in ('chunked','mixed','duplicate-encoding'):
                    self.send_header('Transfer-Encoding','chunked')
                    if mode=='mixed':
                        self.send_header('Content-Length',str(len(raw)))
                    if mode=='duplicate-encoding':
                        self.send_header('Transfer-Encoding','chunked')
                    raw=f'{len(raw):x}\r\n'.encode()+raw+b'\r\n0\r\n\r\n'
                elif mode=='unsupported-encoding':
                    self.send_header('Transfer-Encoding','identity')
                elif mode=='unparsed-chunked':
                    self.send_header('Transfer-Encoding','chunked ')
                elif mode=='close': pass
                else: raise AssertionError(mode)
                self.end_headers()
                try:self.wfile.write(raw)
                except OSError:pass
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.worker=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.worker.start()
        self.addCleanup(self.worker.join)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        class Driver(ExistingContainerDriver):
            def __init__(self):self.calls=[]
            def running(self,spec):return True
            def _run(self,*args):self.calls.append(args)
        self.driver=Driver()
        self.spec={'service':'mimo9b','backend_port':self.server.server_address[1]}

    def coordinator(self,folder):
        journal=Path(folder)/'active-leases.json'
        # Exact historical journal schema represents a prior uncertain lease.
        journal.write_text(json.dumps({'schema':1,'active':{'mimo9b':1}}))
        c=Coordinator({'mimo9b':self.spec},self.driver,max_loaded=1,max_active=1)
        c.configure_recovery(folder)
        self.assertEqual(c.orphaned,{'mimo9b'})
        return c,journal

    def test_ambiguous_slot_headers_cannot_release_durable_unknown_or_stop(self):
        for mode in ('signed-length','duplicate-length','duplicate-conflict','mixed',
                     'duplicate-encoding','unsupported-encoding','unparsed-chunked'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                c,journal=self.coordinator(folder)
                self.driver.calls.clear()
                # Accumulate one lawful sample, then ensure an ambiguous
                # response breaks rather than satisfies the two-sample guard.
                self.state['mode']='length'
                c.recover_orphans()
                self.assertEqual(c.orphan_idle_samples['mimo9b'],1)
                self.state['mode']=mode
                c.recover_orphans()
                self.assertEqual(c.orphaned,{'mimo9b'})
                self.assertEqual(c.orphan_idle_samples['mimo9b'],0)
                self.assertEqual(json.loads(journal.read_text())['active']['mimo9b'],1)
                c.recover_orphans()
                self.assertEqual(c.orphaned,{'mimo9b'})
                with self.assertRaisesRegex(AdmissionError,'BACKEND_SLOTS_BUSY_OR_UNVERIFIED'):
                    self.driver.stop(self.spec)
                self.assertEqual(self.driver.calls,[])
                self.state['mode']='length'
                c.recover_orphans()
                self.assertEqual(c.orphaned,{'mimo9b'})
                c.recover_orphans()
                self.assertEqual(c.orphaned,set())
                self.assertEqual(json.loads(journal.read_text())['active']['mimo9b'],0)

    def test_ambiguous_slot_headers_independently_refuse_driver_stop(self):
        for mode in ('signed-length','duplicate-length','duplicate-conflict','mixed',
                     'duplicate-encoding','unsupported-encoding','unparsed-chunked'):
            with self.subTest(mode=mode):
                self.state['mode']=mode
                self.driver.calls.clear()
                with self.assertRaisesRegex(AdmissionError,'BACKEND_SLOTS_BUSY_OR_UNVERIFIED'):
                    self.driver.stop(self.spec)
                self.assertEqual(self.driver.calls,[])

    def test_complete_length_chunked_and_close_frames_preserve_valid_recovery(self):
        for mode in ('length','chunked','close'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                c,journal=self.coordinator(folder)
                self.state['mode']=mode
                self.driver.calls.clear()
                c.recover_orphans()
                self.assertEqual(c.orphaned,{'mimo9b'})
                c.recover_orphans()
                self.assertEqual(c.orphaned,set())
                self.assertEqual(json.loads(journal.read_text())['active']['mimo9b'],0)
                self.driver.stop(self.spec)
                self.assertEqual(self.driver.calls,[('stop','--time','30','ai-mimo9b')])
