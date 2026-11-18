import os

from datasets import load_from_disk
from tokenizers import Tokenizer, AddedToken
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Digits, Sequence
from tokenizers.processors import ByteLevel as ByteLevelProcess
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer

if __name__ == "__main__":
        dataset = load_from_disk("fineweb_edu_sample_200K")

        tokenizer = Tokenizer(BPE())
        tokenizer.pre_tokenizer = Sequence(
                [ByteLevel(add_prefix_space=False), Digits(individual_digits=True)]
        )
        tokenizer.post_processor = ByteLevelProcess(trim_offsets=False)
        tokenizer.decoder = ByteLevelDecoder()

        special_tokens = [
                AddedToken(token, special=True, normalized=False) 
                for token in ["[PAD]", "[BOS]", "[EOS]"]
        ]
        spare_tokens = [
                AddedToken("f[UNUSED_{i}]", special=True, normalized=False)
                for i in range(10)
        ]

        trainer = BpeTrainer(
                vocab_size=20000,
                initial_alphabet=ByteLevel.alphabet(),
                max_token_length=10,
                special_tokens=special_tokens + spare_tokens,
        )

        def batch_iterator(batch_size=1000):
                text_dataset = dataset.select_columns("text")
                for batch in text_dataset.iter(batch_size):
                    yield batch["text"]

        tokenizer.train_from_iterator(batch_iterator(), trainer=trainer, length=len(dataset))

        model_path = "models/tokenizer.json"
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        tokenizer.save(model_path)


