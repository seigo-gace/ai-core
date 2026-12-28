"""Cold residency regressions: Coordinator and actual driver HTTP readback."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from runtime.model_gate import AdmissionError, Coordinator, ExistingContainerDriver
from runtime.personal_inference_profile import PERSONAL_IDENTITIES
from test_model_gate import FakeDriver, specs


class ColdResidencyTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.spec = dict(specs()['coder'], service='dasd4b', warm=False,
                         model_id=PERSONAL_IDENTITIES['dasd4b'][0],
                         gate_port=PERSONAL_IDENTITIES['dasd4b'][1])
        self.driver = FakeDriver()
        self.coord = Coordinator({'dasd4b': self.spec}, self.driver,
                                 max_loaded=1, max_active=1, idle_seconds=120,
                                 restore_warm=True, personal_model_resource_profile=True,
                                 clock=lambda: self.now)
        self.coord.preflight()

    def tick(self, when):
        self.now = when
        self.coord.reap()

    def test_late_resident_gets_bounded_idle_window(self):
        self.driver.loaded.add('dasd4b')  # observation only, no Gate request
        self.tick(300)
        self.tick(419)
        self.assertEqual(self.driver.ops, [])
        self.tick(420)
        self.assertEqual(self.driver.ops, [('stop', 'dasd4b')])
        self.tick(541)
        self.assertEqual(self.driver.ops, [('stop', 'dasd4b')])

    def test_confirmed_stop_then_new_residency_does_not_inherit_old_deadline(self):
        with self.coord.lease('dasd4b'):
            pass
        self.tick(120)
        self.assertNotIn('dasd4b', self.driver.loaded)
        self.driver.loaded.add('dasd4b')
        self.tick(999)
        self.assertIn('dasd4b', self.driver.loaded)
        self.tick(1119)
        self.assertNotIn('dasd4b', self.driver.loaded)

    def test_absent_observation_retires_stale_idle_deadline(self):
        with self.coord.lease('dasd4b'):
            pass
        self.driver.loaded.clear()
        self.tick(60)
        self.driver.loaded.add('dasd4b')
        self.tick(99)
        self.tick(120)
        self.assertIn('dasd4b', self.driver.loaded)
        self.tick(219)
        self.assertNotIn('dasd4b', self.driver.loaded)

    def test_active_gate_lease_survives_expired_idle_window(self):
        with self.coord.lease('dasd4b'):
            self.tick(600)
            self.assertIn('dasd4b', self.driver.loaded)
        self.tick(719)
        self.assertIn('dasd4b', self.driver.loaded)
        self.tick(720)
        self.assertNotIn('dasd4b', self.driver.loaded)


class SlotFramingTests(unittest.TestCase):
    def test_complete_bounded_slots_required_for_stop(self):
        valid = b'[{"is_processing":false}]'
        state = {'body': valid, 'declared': len(valid), 'status': 200}
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_GET(self):
                self.send_response(state['status'])
                if state['declared'] is not None:
                    self.send_header('Content-Length', str(state['declared']))
                self.end_headers()
                self.wfile.write(state['body'])
        service = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=service.serve_forever, daemon=True)
        thread.start()
        class Driver(ExistingContainerDriver):
            def __init__(self):
                self.calls=[]
            def running(self, _):
                return True
            def _run(self,*args):
                self.calls.append(args)
        driver = Driver()
        spec={'service':'dasd4b', 'backend_port':service.server_address[1]}
        try:
            for body, declared, status in (
                (valid, len(valid)+1, 200), # incomplete declared frame
                (valid.ljust(65536,b' ') + b'garbage', 65543, 200),
                (valid.ljust(65536,b' ') + b'garbage', None, 200),
                (b'[{"is_processing":true}]', 24, 200),
                (b'[{"is_processing":true,"is_processing":false}]', None, 200),
                (b'[{"is_processing":false,"note":NaN}]', None, 200),
                (b'[{"is_processing":false,"note":1e400}]', None, 200),
                (b'[]', 2, 200), (valid, len(valid), 503)):
                with self.subTest(body_length=len(body), declared=declared, status=status):
                    state.update(body=body, declared=declared, status=status)
                    before=list(driver.calls)
                    with self.assertRaisesRegex(AdmissionError,'BACKEND_SLOTS_BUSY_OR_UNVERIFIED'):
                        driver.stop(spec)
                    self.assertEqual(before,driver.calls)
                    coord = Coordinator({'dasd4b': spec}, driver, max_loaded=1, max_active=1)
                    self.assertFalse(coord._backend_slots_idle('dasd4b'))
            state.update(body=valid, declared=len(valid), status=200)
            driver.calls.clear()
            coord = Coordinator({'dasd4b': spec}, driver, max_loaded=1, max_active=1)
            self.assertTrue(coord._backend_slots_idle('dasd4b'))
            driver.stop(spec)
            self.assertEqual(driver.calls, [('stop','--time','30','ai-dasd4b')])
        finally:
            service.shutdown()
            service.server_close()
            thread.join()
