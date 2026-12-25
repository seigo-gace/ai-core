"""No real model: exact measured count fixture and shared reserve arithmetic."""
import unittest
from runtime.model_context_capacity import measured_context_capacity, maximum_input_tokens


class ContextCapacityTests(unittest.TestCase):
    def capacity(self, *, input_tokens=3000, requested_max_tokens=512, context_tokens=8192):
        return measured_context_capacity(context_tokens=context_tokens,
            input_tokens=input_tokens, requested_max_tokens=requested_max_tokens,
            margin_tokens=32, min_output_tokens=256)

    def test_exact_full_and_partial_fit_are_distinct(self):
        full=self.capacity(input_tokens=7648)
        self.assertTrue(full['full_request_fits'])
        self.assertEqual(full['input_reduction_required_tokens'],0)
        partial=self.capacity(input_tokens=7649)
        self.assertFalse(partial['full_request_fits'])
        self.assertEqual(partial['effective_max_tokens'],511)
        self.assertEqual(partial['input_reduction_required_tokens'],1)
        blocked=self.capacity(input_tokens=8000)
        self.assertEqual(blocked['effective_max_tokens'],0)
        self.assertEqual(blocked['input_reduction_required_tokens'],352)

    def test_valid_small_completion_and_oversized_original(self):
        self.assertEqual(self.capacity(input_tokens=8159,requested_max_tokens=1)['effective_max_tokens'],1)
        over=self.capacity(input_tokens=9000)
        self.assertEqual(over['effective_max_tokens'],0)
        self.assertFalse(over['full_request_fits'])
        self.assertEqual(over['input_reduction_required_tokens'],1352)
        self.assertEqual(maximum_input_tokens(16384,1024,1024),14336)

    def test_no_boolean_float_or_estimate_as_count(self):
        for invalid in (True,False,0,-1,1.5,'3',None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.capacity(input_tokens=invalid)


if __name__ == '__main__':
    unittest.main()
