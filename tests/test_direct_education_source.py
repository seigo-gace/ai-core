import unittest
from types import SimpleNamespace
from runtime.qwen_distillation import digest,validate_examples,MODEL,DIRECT_NATIVE_SCHEMA
from runtime.training_owner_worker import direct_original_practice,student_practice_messages
class DirectEducationSourceTests(unittest.TestCase):
    def test_exact_trained_source_exercise_contains_no_teacher_answer(self):
        version="direct-native-fixture"
        row={"schema":DIRECT_NATIVE_SCHEMA,"dataset_version":version,"student_model":MODEL,
             "source_locator":{"repo":"Banaxi-Tech/Deepseek-V4-Reasoning-Code-2500","revision":"4fe95cc9ffb21c820d22f162f94c232d57e48a62","file":"train.csv",
                  "file_sha256":"a"*64,"row_index":0,"source_row_sha256":"b"*64,"split":"train"},
             "teacher_model":"deepseek-v4","messages":[{"role":"user","content":"  original question  "},{"role":"assistant","content":"unique teacher answer"}]}
        dd=digest(validate_examples([row],MODEL));binding=SimpleNamespace(dataset_version=version,model=MODEL)
        receipt={"owner_binding":{"dataset_digest":dd},"rights_receipt_sha256":"c"*64,"consumption_digest":"d"*64}
        batch={"dataset_version":version,"dataset_digest":dd,"rights_receipt_sha256":"c"*64,"rows":[row]}
        practice=direct_original_practice(binding,receipt,batch)
        exercise,messages=student_practice_messages(practice,practice["exercises"][0]["case_id"],"qwen35")
        self.assertEqual(exercise["review_input"]["instruction"],row["messages"][0]["content"])
        self.assertNotIn("unique teacher answer",str(practice))
        self.assertNotIn("unique teacher answer",str(messages))
