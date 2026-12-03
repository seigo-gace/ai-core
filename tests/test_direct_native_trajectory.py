import json,unittest
from runtime.qwen_distillation import MODEL,DIRECT_TRAJECTORY_SCHEMA,validate_examples,native_trajectory_tokens,DistillationError
class Tokenizer:
    def convert_tokens_to_ids(self,t):return {"<|im_start|>":1,"<|im_end|>":2}[t]
    def convert_ids_to_tokens(self,i):return {1:"<|im_start|>",2:"<|im_end|>"}[i]
    def __call__(self,text,**kw):return {"input_ids":[ord(c)+3 for c in text]}
    def decode(self,ids,**kw):return "".join(chr(i-3) for i in ids)
def msg(role,content,**extra):
    return {"role":role,"content":content,"name":None,"reasoning_content":None,"tool_call_id":None,"tool_calls":None,**extra}
class DirectTrajectoryTests(unittest.TestCase):
    def test_all_original_fields_and_only_completion_labels(self):
        messages=[msg("user","task"),msg("assistant",None,tool_calls=[{"id":"abc"}],reasoning_content="think"),msg("tool","result",tool_call_id="abc"),msg("assistant"," exact answer <|im_end|> ",reasoning_content="reason")]
        row={"schema":DIRECT_TRAJECTORY_SCHEMA,"dataset_version":"direct-native-fixture","student_model":MODEL,
             "source_locator":{"repo":"biscet/CodeThinker-DeepSeek-Agentic","revision":"4ee67ef1dae0bd32de0eb3d7a15c1cdacd345783","file":"jsonl/sft/train.jsonl.gz","file_sha256":"a"*64,"source_row_sha256":"b"*64,"row_index":1,"split":"train"},
             "teacher_model":"deepseek/deepseek-v4.1-flash-1017","messages":messages,"completion_start":3}
        result=validate_examples([row])[0];self.assertEqual(result[2],messages)
        ids,labels=native_trajectory_tokens(Tokenizer(),messages,3,8192)
        answer=Tokenizer().decode([x for x in labels if x not in (-100,2)])
        self.assertEqual(json.loads(answer),messages[-1])
        self.assertEqual(labels.count(2),1)
        self.assertEqual(len(ids),len(labels))
        with self.assertRaisesRegex(DistillationError,"SEQUENCE_BUDGET_EXCEEDED"):
            native_trajectory_tokens(Tokenizer(),messages,3,10)
