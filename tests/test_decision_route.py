import json,os,tempfile,threading,unittest,urllib.request,urllib.error
from pathlib import Path
from types import SimpleNamespace
from http.server import ThreadingHTTPServer
from runtime.training_owner import owner_server,OwnerClient
from runtime.model_gate import make_handler

class DecisionRouteTests(unittest.TestCase):
    def test_existing_authenticated_gate_and_owner_preserve_choice_order(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);os.chmod(folder,0o700)
            seen=[]
            def qualify(request):
                seen.append(list(request["requests"][0]["questions"]["x"]["criteria"]))
                return {"scope":"CANDIDATE_QUALIFICATION_NOT_ADOPTED","answers":seen[-1]}
            owner=owner_server(folder,os.geteuid(),lambda *a:None,lambda *a:None,decision_qualify=qualify)
            ot=threading.Thread(target=owner.serve_forever,daemon=True);ot.start()
            try:
                client=OwnerClient(folder,os.geteuid())
                ctl=SimpleNamespace(decision_qualify=client.qualify_decision)
                for model,expected in (("qwen35",200),("coder",404)):
                    gate=ThreadingHTTPServer(("127.0.0.1",0),make_handler(None,model,"test-key",training_owner=ctl))
                    gt=threading.Thread(target=gate.serve_forever,daemon=True);gt.start()
                    try:
                        body=json.dumps({"requests":[{"state":"x","questions":{"x":{"type":"choice","instructions":"Pick","criteria":{"z":"first","a":"second"}}}}],"merge_adapter":False}).encode()
                        url="http://127.0.0.1:"+str(gate.server_port)+"/internal/decision/qualify"
                        with self.assertRaises(urllib.error.HTTPError) as err:
                            urllib.request.urlopen(urllib.request.Request(url,data=body),timeout=5)
                        self.assertEqual(err.exception.code,401)
                        req=urllib.request.Request(url,data=body,headers={"Authorization":"Bearer test-key"})
                        if expected==200:
                            with urllib.request.urlopen(req,timeout=5) as resp:
                                self.assertEqual(json.load(resp)["answers"],["z","a"])
                        else:
                            with self.assertRaises(urllib.error.HTTPError) as err:urllib.request.urlopen(req,timeout=5)
                            self.assertEqual(err.exception.code,expected)
                    finally:
                        gate.shutdown();gate.server_close();gt.join()
                self.assertEqual(seen,[["z","a"]])
            finally:
                owner.shutdown();owner.server_close();ot.join()

    def test_current_personal_model_gates_never_enter_legacy_decision_callback(self):
        from unittest.mock import Mock
        callback=Mock(return_value={"scope":"CANDIDATE_QUALIFICATION_NOT_ADOPTED"})
        owner=SimpleNamespace(decision_qualify=callback)
        body=json.dumps({"requests":[{"state":"fixture","questions":{"q":{"type":"choice","instructions":"Choose","criteria":{"a":"A","b":"B"}}}}],"merge_adapter":False}).encode()
        for model in ("deepseek4b","qwen38","mimo9b","dasd4b","qwen35"):
            gate=ThreadingHTTPServer(("127.0.0.1",0),make_handler(None,model,"test-key",training_owner=owner))
            thread=threading.Thread(target=gate.serve_forever,daemon=True);thread.start()
            try:
                url="http://127.0.0.1:"+str(gate.server_port)+"/internal/decision/qualify"
                with self.assertRaises(urllib.error.HTTPError) as err:urllib.request.urlopen(urllib.request.Request(url,data=body),timeout=5)
                self.assertEqual(err.exception.code,401)
                req=urllib.request.Request(url,data=body,headers={"Authorization":"Bearer test-key"})
                if model=="qwen35":
                    with urllib.request.urlopen(req,timeout=5) as resp:self.assertEqual(json.load(resp),{"scope":"CANDIDATE_QUALIFICATION_NOT_ADOPTED"})
                else:
                    with self.assertRaises(urllib.error.HTTPError) as err:urllib.request.urlopen(req,timeout=5)
                    self.assertEqual(err.exception.code,404);callback.assert_not_called()
            finally:gate.shutdown();gate.server_close();thread.join()
        callback.assert_called_once_with(body.decode())

    def test_unconfigured_owner_never_qualifies(self):
        gate=ThreadingHTTPServer(("127.0.0.1",0),make_handler(None,"qwen35","test-key",training_owner=None))
        thread=threading.Thread(target=gate.serve_forever,daemon=True);thread.start()
        try:
            req=urllib.request.Request("http://127.0.0.1:"+str(gate.server_port)+"/internal/decision/qualify",data=b"{}",headers={"Authorization":"Bearer test-key"})
            with self.assertRaises(urllib.error.HTTPError) as err:urllib.request.urlopen(req,timeout=5)
            self.assertEqual(err.exception.code,503);self.assertEqual(json.load(err.exception)["error"]["code"],"DECISION_OWNER_NOT_CONFIGURED")
        finally:gate.shutdown();gate.server_close();thread.join()
