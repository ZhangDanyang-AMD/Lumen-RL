import copy
import unittest

from generation_contract import validated_generation, token_sha256


class GenerationContractTests(unittest.TestCase):
    def setUp(self):
        self.prompt = [1, 3, 4]
        self.output = {'prompt_token_ids': self.prompt[:], 'token_ids': [5, 6, 2], 'logprobs': [-1.2, -0.4, -2.0]}

    def test_preserves_exact_chosen_token_alignment_and_eos(self):
        result = validated_generation(self.output, self.prompt, vocab_size=20, eos_id=2)
        self.assertEqual(result['response_token_ids'], [5, 6, 2])
        self.assertEqual(result['generation_logprobs'], [-1.2, -0.4, -2.0])
        self.assertEqual(result['stop_reason'], 'eos')
        self.assertEqual(result['response_token_ids_sha256'], token_sha256([5, 6, 2]))

    def test_missing_or_misaligned_logprobs_are_rejected(self):
        for bad in (None, [], [-1.0], [float('nan')]*3, [float('inf')]*3):
            row = dict(self.output, logprobs=bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validated_generation(row, self.prompt, vocab_size=20, eos_id=2)

    def test_changed_prompt_out_of_vocab_and_early_eos_are_rejected(self):
        for patch in ({'prompt_token_ids':[1,4,3]}, {'token_ids':[5,20,2]}, {'token_ids':[2,5,6]}, {'token_ids':[True,6,2]}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validated_generation(dict(self.output, **patch), self.prompt, vocab_size=20, eos_id=2)

    def test_non_eos_short_output_is_not_silently_accepted(self):
        with self.assertRaises(ValueError):
            validated_generation(dict(self.output, token_ids=[5,6,7]), self.prompt, vocab_size=20, eos_id=2)

    def test_exact_cap_without_eos_is_valid_diagnostic(self):
        output = {'prompt_token_ids':self.prompt, 'token_ids':[5]*256, 'logprobs':[-2.0]*256}
        self.assertEqual(validated_generation(output, self.prompt, vocab_size=20, eos_id=2)['stop_reason'], 'length_cap')


if __name__ == '__main__':
    unittest.main()
