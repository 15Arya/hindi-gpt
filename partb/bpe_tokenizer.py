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
        self.token_to_id = {}
        self.id_to_token = {}
        for token in self.special_tokens:
            idx = len(self.token_to_id)
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token
        idx = len(self.token_to_id)
        self.token_to_id[self.EOW_TOKEN] = idx
        self.id_to_token[idx] = self.EOW_TOKEN
        # Byte-level: add all 256 bytes as base tokens
        for b in range(256):
            token = bytes([b])  # raw byte as token
            idx = len(self.token_to_id)
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token

    def _tokenize_word(self, word):
        if not word:
            return []
        # Convert word to bytes, each byte is a token
        byte_tokens = [bytes([b]) for b in word.encode('utf-8')]
        return byte_tokens + [self.EOW_TOKEN]

    def _build_word_freqs(self, corpus):

        word_freqs = defaultdict(int)
        for line in corpus:
            words = line.split()
            for word in words:
                token_seq = tuple(self._tokenize_word(word))
                if token_seq:
                    word_freqs[token_seq] += 1
        return word_freqs

    def _get_pair_stats(self, word_freqs):

        digram_stats = defaultdict(int)
        for word_tokens, freq in word_freqs.items():
            for i in range(len(word_tokens) - 1):
                pair = (word_tokens[i], word_tokens[i + 1])
                digram_stats[pair] += freq
        return digram_stats

    def _atomic_merge_step(self, word_list, pair, new_token):

        new_word = []
        i = 0
        while i < len(word_list):
            # Check if current position matches the pair
            if i < len(word_list) - 1 and word_list[i] == pair[0] and word_list[i + 1] == pair[1]:
                new_word.append(new_token)
                i += 2  # Skip both tokens of the pair
            else:
                new_word.append(word_list[i])
                i += 1
        return new_word

    def train(self, corpus):

        #  Build initial character-level vocabulary
        self._build_initial_vocab(corpus)

        #  Build word frequency table
        word_freqs = self._build_word_freqs(corpus)

        # Iteratively merge pairs until we reach target vocab size
        num_merges = self.target_vocab_size - len(self.token_to_id)

        # Begin iterative vocabulary construction.
        for _ in range(num_merges):
            # Count all pair frequencies
            digram_stats = self._get_pair_stats(word_freqs)

            if not digram_stats:
                break  # No more pairs to merge


            def _pair_sort_key(p):

                a = p[0].hex() if isinstance(p[0], bytes) else p[0]
                b = p[1].hex() if isinstance(p[1], bytes) else p[1]
                return (digram_stats[p], a, b)

            best_pair = max(digram_stats, key=_pair_sort_key)

            # Handle bytes + bytes, bytes + str, str + bytes, str + str
            a, b = best_pair
            if isinstance(a, bytes) and isinstance(b, bytes):
                new_token = a + b
            elif isinstance(a, bytes) and isinstance(b, str):
                new_token = a + b.encode('utf-8')
            elif isinstance(a, str) and isinstance(b, bytes):
                new_token = a.encode('utf-8') + b
            else:
                new_token = a + b
            # Add new token to vocabulary
            idx = len(self.token_to_id)
            self.token_to_id[new_token] = idx
            self.id_to_token[idx] = new_token

            # Record the merge
            self.merges.append(best_pair)

            # Apply merge to all words in word_freqs
            new_word_freqs = {}
            for word_tokens, freq in word_freqs.items():
                new_tokens = self._atomic_merge_step(list(word_tokens), best_pair, new_token)
                new_word_freqs[tuple(new_tokens)] = freq
            word_freqs = new_word_freqs
        # raise NotImplementedError("Training method not implemented yet.")

    def _merge_tokens(self, a, b):

        if isinstance(a, bytes) and isinstance(b, bytes):
            return a + b
        elif isinstance(a, bytes) and isinstance(b, str):
            return a + b.encode('utf-8')
        elif isinstance(a, str) and isinstance(b, bytes):
            return a.encode('utf-8') + b
        return a + b

    def encode(self, text):

        # Begin encoding the user given input text.
        token_ids = []
        words = text.split()

        for word in words:
            # Start with character-level tokens
            tokens = self._tokenize_word(word)

            # Apply all merges in order
            for pair in self.merges:

                a, b = pair
                if isinstance(a, bytes) and isinstance(b, bytes):
                    new_token = a + b
                elif isinstance(a, bytes) and isinstance(b, str):
                    new_token = a + b.encode('utf-8')
                elif isinstance(a, str) and isinstance(b, bytes):
                    new_token = a.encode('utf-8') + b
                else:
                    new_token = a + b
                tokens = self._atomic_merge_step(tokens, pair, new_token)

            # Convert tokens to IDs
            for token in tokens:
                if token in self.token_to_id:
                    token_ids.append(self.token_to_id[token])
                else:
                    token_ids.append(self.token_to_id[self.UNK_TOKEN])

        return token_ids
        # raise NotImplementedError("Encoding method not implemented yet.")

    def decode(self, token_ids):
        # Begin decoding the user given input text.
        tokens = []
        for tid in token_ids:
            if tid in self.id_to_token:
                tokens.append(self.id_to_token[tid])
            else:
                tokens.append(self.UNK_TOKEN)

        eow_bytes = self.EOW_TOKEN.encode('utf-8')  # b'</w>'

        byte_buffer = b""
        text_parts = []
        for token in tokens:
            if token in self.special_tokens:
                continue
            if token == self.EOW_TOKEN:
                # String EOW (not merged with anything)
                text_parts.append(byte_buffer.decode('utf-8', errors='replace'))
                text_parts.append(" ")
                byte_buffer = b""
            elif isinstance(token, bytes):
                if token.endswith(eow_bytes):
                    # Merged token ending with </w> in bytes
                    byte_buffer += token[:-len(eow_bytes)]
                    text_parts.append(byte_buffer.decode('utf-8', errors='replace'))
                    text_parts.append(" ")
                    byte_buffer = b""
                else:
                    byte_buffer += token
            elif isinstance(token, str):
                byte_buffer += token.encode('utf-8')

        if byte_buffer:
            text_parts.append(byte_buffer.decode('utf-8', errors='replace'))

        return "".join(text_parts).rstrip()

    def _token_to_str(self, token):

        if isinstance(token, bytes):
            return "BYTE:" + token.hex()
        return token

    def _str_to_token(self, s):

        if isinstance(s, str) and s.startswith("BYTE:"):
            return bytes.fromhex(s[5:])
        return s

    def save(self, filepath):

        os.makedirs(filepath, exist_ok=True)
        # Convert byte tokens to hex strings for JSON
        safe_token_to_id = {self._token_to_str(k): v for k, v in self.token_to_id.items()}
        safe_merges = [(self._token_to_str(p[0]), self._token_to_str(p[1])) for p in self.merges]
        data = {
            "target_vocab_size": self.target_vocab_size,
            "special_tokens": self.special_tokens,
            "token_to_id": safe_token_to_id,
            "merges": safe_merges,
        }
        with open(os.path.join(filepath, "tokenizer.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, filepath):

        with open(os.path.join(filepath, "tokenizer.json"), "r", encoding="utf-8") as f:
            data = json.load(f)
        self.target_vocab_size = data["target_vocab_size"]
        self.special_tokens = data["special_tokens"]

        # Convert hex strings back to byte tokens

        self.token_to_id = {self._str_to_token(k): v for k, v in data["token_to_id"].items()}
        self.merges = [(self._str_to_token(p[0]), self._str_to_token(p[1])) for p in data["merges"]]
        self.id_to_token = {int(v): k for k, v in self.token_to_id.items()}

    def get_vocab_size(self):
        """Return the current vocabulary size."""
        return len(self.token_to_id)
        # raise NotImplementedError("Get vocab size method not implemented yet.")
    
    def get_unk_id(self):
        """Return the ID of the UNK token."""
        return self.token_to_id[self.UNK_TOKEN]
        # raise NotImplementedError("Get unk id method not implemented yet.")
