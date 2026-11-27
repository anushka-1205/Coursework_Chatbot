"""Quantized multilingual E5 retrieval embeddings on a local CPU."""

import numpy as np


MODEL = "Xenova/multilingual-e5-small"
REVISION = "761b726"
MAX_TOKENS = 256
BATCH_SIZE = 24


class MultilingualEncoder:
    name = f"{MODEL}:{REVISION}:int8:{MAX_TOKENS}"

    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        tokenizer = hf_hub_download(MODEL, "tokenizer.json", revision=REVISION)
        model = hf_hub_download(MODEL, "onnx/model_int8.onnx", revision=REVISION)
        self.tokenizer = Tokenizer.from_file(tokenizer)
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.pad_token = self.tokenizer.token_to_id("<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 6
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}

    def _encode(self, texts, prefix):
        encoded = self.tokenizer.encode_batch([prefix + text for text in texts])
        rows = sorted(range(len(encoded)), key=lambda row: len(encoded[row].ids))
        vectors = np.empty((len(rows), 384), dtype=np.float32)
        for offset in range(0, len(rows), BATCH_SIZE):
            batch = rows[offset:offset + BATCH_SIZE]
            length = max(len(encoded[row].ids) for row in batch)
            ids = np.full((len(batch), length), self.pad_token, dtype=np.int64)
            mask = np.zeros_like(ids)
            for i, row in enumerate(batch):
                tokens = encoded[row].ids
                ids[i, :len(tokens)] = tokens
                mask[i, :len(tokens)] = 1
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.session.run(None, feed)[0]
            pooled = (hidden * mask[..., None].astype(np.float32)).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            vectors[batch] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        return vectors

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "passage: ")

    def encode_query(self, query: str) -> np.ndarray:
        return self._encode([query], "query: ")[0]
