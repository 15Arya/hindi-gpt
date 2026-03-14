import json
import os
from collections import defaultdict

class BPETokenizer:


    # Special token constants
    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    EOW_TOKEN = "</w>"  # End-of-word marker

    def __init__(self, vocab_size=1000, special_tokens=None):
        self.target_vocab_size = vocab_size

        # Special tokens
        if special_tokens is None:
            self.special_tokens = [self.PAD_TOKEN, self.UNK_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN]
        else:
            self.special_tokens = special_tokens

        # Token <-> ID mappings
        self.token_to_id = {}
        self.id_to_token = {}

        # Merge rules learned during training (in order)
        self.merges = []
        # raise NotImplementedError("BPETokenizer initialization not implemented yet.")

    def _build_initial_vocab(self, corpus):

        # Start with special tokens
        self.token_to_id = {}
        self.id_to_token = {}

        for token in self.special_tokens:
            idx = len(self.token_to_id)
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token

        # Add end-of-word marker
        idx = len(self.token_to_id)
        self.token_to_id[self.EOW_TOKEN] = idx
        self.id_to_token[idx] = self.EOW_TOKEN

        # Find all unique characters in corpus
        chars = set()
        for line in corpus:
            for ch in line:
                chars.add(ch)

        # Add characters sorted for deterministic behavior
        for ch in sorted(chars):
            if ch not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[ch] = idx
                self.id_to_token[idx] = ch

    def _tokenize_word(self, word):

        if not word:
            return []
        return list(word) + [self.EOW_TOKEN]

    def _build_word_freqs(self, corpus):

        word_freqs = defaultdict(int)
        for line in corpus:
            words = line.split()
            for word in words:
                token_seq = tuple(self._tokenize_word(word))
                if token_seq:
                    word_freqs[token_seq] += 1
        return word_freqs

    def get_vocab_size(self):
        """Return the current vocabulary size."""
        return len(self.token_to_id)
        # raise NotImplementedError("Get vocab size method not implemented yet.")
    
    def get_unk_id(self):
        """Return the ID of the UNK token."""
        return self.token_to_id[self.UNK_TOKEN]
        # raise NotImplementedError("Get unk id method not implemented yet.")
