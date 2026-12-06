import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from runtime.decision_fern import render_rows,predict

ROW={"kind":"noul","state":"原文","question":"Verified?","options":["false","true"]}
class FernTests(unittest.TestCase):
    def test_prompt_and_order(self):
        got=render_rows([ROW,{"kind":"choice","state":"原文","question":"Which?","options":["甲","乙"]}])
        self.assertEqual([r.labels for r in got],[["yes","no"],["A","B"]])
        self.assertIn("原文",got[0].messages[1]["content"])
        self.assertIn("甲",got[1].messages[1]["content"])
    def test_native_logit_mapping_and_no_truncation(self):
        class Tok:
            def __call__(self,texts,**kw):
                assert kw["truncation"] is False
                return {"attention_mask":torch.ones((1,3),dtype=torch.long),"input_ids":torch.ones((1,3),dtype=torch.long)}
        class Model:
            def __call__(self,**kw):
                self.kw=kw
                return SimpleNamespace(logits=torch.tensor([[[0.,3.,1.]]]))
        model=Model(); tok=Tok()
        with patch("runtime.third_party.fern.student.prompt_text",return_value="prompt"),patch("runtime.third_party.fern.student.label_token_ids",side_effect=lambda tok,lab:[1] if lab=="yes" else [2]):
            p=predict(model,tok,[ROW],fence=lambda:True,max_length=3)
            self.assertGreater(p[0][1],p[0][0])
            self.assertEqual(model.kw["logits_to_keep"],1)
            with self.assertRaisesRegex(ValueError,"FULL_CONTEXT_REQUIRED"):
                predict(model,tok,[ROW],fence=lambda:True,max_length=2)
