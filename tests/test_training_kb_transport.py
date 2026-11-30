"""Existing owner socket + private KB session transport regression."""
import os
from pathlib import Path
import tempfile
import threading
import unittest
from runtime import training_owner as owner, training_kb_transport as kb
from runtime.model_gate import AdmissionError


class KBTransportTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root=Path(temp.name); self.uid=os.geteuid()
        self.session=kb.KBSession()
        self.server=owner.owner_server(self.root,self.uid,lambda *_:None,lambda *_:None,
                                       kb_session=self.session)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.addCleanup(self.stop)

    def stop(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(2)

    def connect(self):
        sock=kb._socket(self.root,self.uid)
        stream=sock.makefile("rwb")
        owner.write_message(stream,{"op":"kb_session","schema":kb.SCHEMA})
        self.assertEqual(kb.read_frame(stream),{"schema":kb.SCHEMA,"state":"READY"})
        self.addCleanup(sock.close);self.addCleanup(stream.close)
        return sock,stream

    def test_actual_socket_roundtrip_and_denial(self):
        sock,stream=self.connect()
        def respond():
            request=kb.read_frame(stream)
            self.assertEqual(request["op"],"read_authorized_verified_batch")
            self.assertEqual(request["args"],[{"packet_digest":"a"*64}])
            kb.write_frame(stream,{"schema":kb.SCHEMA,"id":request["id"],"ok":True,
                                   "result":{"rows":["x"*40000]}})
            request=kb.read_frame(stream)
            kb.write_frame(stream,{"schema":kb.SCHEMA,"id":request["id"],"ok":False,
                                   "error":"OWNER_DENIED"})
        thread=threading.Thread(target=respond,daemon=True);thread.start()
        result=kb.call(self.root,self.uid,"read_authorized_verified_batch",{"packet_digest":"a"*64})
        self.assertEqual(len(result["rows"][0]),40000)
        with self.assertRaisesRegex(AdmissionError,"OWNER_DENIED"):
            kb.call(self.root,self.uid,"read_auto_coverage","a"*64)
        thread.join(2)
        self.assertIsNone(owner.OwnerClient(self.root,self.uid).read("start","qwen35",{}))

    def test_caller_cannot_supply_training_receipt(self):
        with self.assertRaisesRegex(AdmissionError,"OPERATION_INVALID"):
            kb.call(self.root,self.uid,"record_kb_consumption",{},{"stage":"TRAINED"})
        with self.assertRaisesRegex(AdmissionError,"CONSUMPTION_OWNER_NOT_CONNECTED"):
            kb.call(self.root,self.uid,"record_kb_consumption",{})
    
    def test_no_peer_or_unknown_operation_fails_closed(self):
        with self.assertRaisesRegex(AdmissionError,"SESSION_UNAVAILABLE"):
            kb.call(self.root,self.uid,"probe")
        with self.assertRaisesRegex(AdmissionError,"OPERATION_INVALID"):
            kb.call(self.root,self.uid,"execute","not an operation")

    def test_wrong_response_does_not_replay(self):
        sock,stream=self.connect()
        def respond():
            request=kb.read_frame(stream)
            kb.write_frame(stream,{"schema":kb.SCHEMA,"id":"wrong","ok":True,"result":{}})
        thread=threading.Thread(target=respond,daemon=True);thread.start()
        with self.assertRaisesRegex(AdmissionError,"OUTCOME_UNKNOWN"):
            kb.call(self.root,self.uid,"read_kb_consumption",{})
        with self.assertRaisesRegex(AdmissionError,"SESSION_UNAVAILABLE"):
            kb.call(self.root,self.uid,"probe")
        thread.join(2)


if __name__=="__main__":unittest.main()
