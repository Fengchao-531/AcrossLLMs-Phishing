"""
DetectLLM feature extraction with local Hugging Face models.

This module implements the core scoring ideas from:
Su et al. (2023), "DetectLLM: Leveraging Log Rank Information for Zero-Shot
Detection of Machine-Generated Text".

Implemented scores
1. Log-Likelihood:
   Mean per-token log probability under a causal language model.
2. Log-Rank:
   Mean observed log rank of the gold next token.
3. LRR:
   DetectLLM-LRR = - mean_log_likelihood / mean_log_rank.
4. NPR:
   DetectLLM-NPR = mean(perturbed_log_rank) / original_log_rank.

Notes
1. The paper used large perturbation models such as T5-3B for the best NPR
   results. This script defaults to a smaller T5 model for practicality, but
   the perturbation model is configurable.
2. The official repository computes rank by sorting the full vocabulary. Here
   we use an equivalent and cheaper formulation:
   rank = 1 + count(logits > gold_logit).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer


FILL_PATTERN = re.compile(r"<extra_id_\d+>")


@dataclass
class TokenScore:
    position: int
    token: str
    log_likelihood: float
    rank: int
    log_rank: float


@dataclass
class PerturbationScore:
    index: int
    text: str
    mean_log_rank: float


@dataclass
class DetectLLMSummary:
    total_tokens: int
    scored_tokens: int
    original_token_count: int
    effective_token_count: int
    was_truncated: int
    mean_log_likelihood: Optional[float]
    mean_rank: Optional[float]
    mean_log_rank: Optional[float]
    lrr: Optional[float]
    n_perturbations_requested: int
    n_perturbations_used: int
    mean_perturbed_log_rank: Optional[float]
    npr: Optional[float]


def _mean(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return statistics.fmean(values)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _safe_divide(numerator: Optional[float], denominator: Optional[float]) -> Optional[float]:
    if numerator is None or denominator in (None, 0.0):
        return None
    return numerator / denominator


class CausalLMScorer:
    """Scores text with a causal language model."""

    def __init__(self, model_name_or_path: str = "gpt2", device: str = "auto") -> None:
        self.model_name_or_path = model_name_or_path
        self.device = _resolve_device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path)
        self.model.to(self.device)
        self.model.eval()

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def max_positions(self) -> int:
        for attr in ("max_position_embeddings", "n_positions"):
            value = getattr(self.model.config, attr, None)
            if isinstance(value, int) and value > 0:
                return value
        return 1024

    def truncate_text(self, text: str) -> Tuple[str, int, int, int]:
        token_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        original_token_count = len(token_ids)
        max_positions = self.max_positions()
        allowed_tokens = max(2, max_positions)
        if original_token_count <= allowed_tokens:
            return text, original_token_count, original_token_count, 0

        truncated_ids = token_ids[:allowed_tokens]
        truncated_text = self.tokenizer.decode(
            truncated_ids,
            clean_up_tokenization_spaces=False,
            skip_special_tokens=True,
        )
        return truncated_text, original_token_count, len(truncated_ids), 1

    def score_text(self, text: str) -> Dict[str, Any]:
        truncated_text, original_count, effective_count, was_truncated = self.truncate_text(text)
        tokenized = self.tokenizer(truncated_text, return_tensors="pt").to(self.device)
        input_ids = tokenized["input_ids"]

        if input_ids.shape[1] < 2:
            raise ValueError("Text is too short to score. Need at least two model tokens.")

        with torch.no_grad():
            logits = self.model(**tokenized).logits[:, :-1, :]

        labels = input_ids[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        token_log_likelihoods = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

        gold_logits = logits.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        ranks = (logits > gold_logits.unsqueeze(-1)).sum(dim=-1) + 1
        log_ranks = torch.log(ranks.float())

        token_ids = labels[0].detach().cpu().tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(token_ids)

        token_scores = [
            TokenScore(
                position=position,
                token=token,
                log_likelihood=float(token_log_likelihoods[0, position].item()),
                rank=int(ranks[0, position].item()),
                log_rank=float(log_ranks[0, position].item()),
            )
            for position, token in enumerate(tokens)
        ]

        mean_log_likelihood = float(token_log_likelihoods.mean().item())
        mean_rank = float(ranks.float().mean().item())
        mean_log_rank = float(log_ranks.mean().item())

        return {
            "text": truncated_text,
            "original_token_count": original_count,
            "effective_token_count": effective_count,
            "was_truncated": was_truncated,
            "token_scores": [asdict(score) for score in token_scores],
            "mean_log_likelihood": mean_log_likelihood,
            "mean_rank": mean_rank,
            "mean_log_rank": mean_log_rank,
        }


class T5PerturbationGenerator:
    """
    Word-level masking + T5 infilling, adapted from the official DetectLLM repo.
    """

    def __init__(
        self,
        model_name_or_path: str = "t5-small",
        device: str = "auto",
        mask_top_p: float = 1.0,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.device = _resolve_device(device)
        self.mask_top_p = mask_top_p

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def count_masks(texts: Sequence[str]) -> List[int]:
        return [len([token for token in text.split() if token.startswith("<extra_id_")]) for text in texts]

    def tokenize_and_mask(
        self,
        text: str,
        pct_words_masked: float,
        span_length: int,
        buffer_size: int,
        ceil_pct: bool = False,
    ) -> str:
        tokens = text.split(" ")
        if len(tokens) <= max(2, span_length):
            return text

        mask_string = "<<<mask>>>"
        n_spans = pct_words_masked * len(tokens) / (span_length + buffer_size * 2)
        if ceil_pct:
            n_spans = math.ceil(n_spans)
        n_spans = max(1, int(n_spans))

        n_masks = 0
        max_start = max(1, len(tokens) - span_length)
        while n_masks < n_spans:
            start = int(np.random.randint(0, max_start))
            end = min(len(tokens), start + span_length)
            search_start = max(0, start - buffer_size)
            search_end = min(len(tokens), end + buffer_size)
            if mask_string not in tokens[search_start:search_end]:
                tokens[start:end] = [mask_string]
                n_masks += 1

        num_filled = 0
        for idx, token in enumerate(tokens):
            if token == mask_string:
                tokens[idx] = f"<extra_id_{num_filled}>"
                num_filled += 1

        return " ".join(tokens)

    def replace_masks(self, texts: Sequence[str]) -> List[str]:
        n_expected = self.count_masks(texts)
        if not n_expected or max(n_expected) == 0:
            return list(texts)

        stop_id = self.tokenizer.encode(f"<extra_id_{max(n_expected)}>")[0]
        tokenized = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.tokenizer.model_max_length,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **tokenized,
                max_length=150,
                do_sample=True,
                top_p=self.mask_top_p,
                num_return_sequences=1,
                eos_token_id=stop_id,
            )

        return self.tokenizer.batch_decode(outputs, skip_special_tokens=False)

    @staticmethod
    def extract_fills(texts: Sequence[str]) -> List[List[str]]:
        cleaned = [text.replace("<pad>", "").replace("</s>", "").strip() for text in texts]
        fills = [FILL_PATTERN.split(text)[1:-1] for text in cleaned]
        return [[part.strip() for part in fill_list] for fill_list in fills]

    @classmethod
    def apply_extracted_fills(cls, masked_texts: Sequence[str], extracted_fills: Sequence[Sequence[str]]) -> List[str]:
        split_tokens = [text.split(" ") for text in masked_texts]
        n_expected = cls.count_masks(masked_texts)
        filled_texts: List[str] = []

        for tokens, fills, expected in zip(split_tokens, extracted_fills, n_expected):
            if expected == 0:
                filled_texts.append(" ".join(tokens))
                continue
            if len(fills) < expected:
                filled_texts.append("")
                continue
            for fill_idx in range(expected):
                mask_token = f"<extra_id_{fill_idx}>"
                tokens[tokens.index(mask_token)] = fills[fill_idx]
            filled_texts.append(" ".join(tokens))

        return filled_texts

    def perturb_texts_once(
        self,
        texts: Sequence[str],
        pct_words_masked: float,
        span_length: int,
        buffer_size: int,
        ceil_pct: bool = False,
    ) -> List[str]:
        masked_texts = [
            self.tokenize_and_mask(
                text,
                pct_words_masked=pct_words_masked,
                span_length=span_length,
                buffer_size=buffer_size,
                ceil_pct=ceil_pct,
            )
            for text in texts
        ]
        raw_fills = self.replace_masks(masked_texts)
        extracted_fills = self.extract_fills(raw_fills)
        perturbed_texts = self.apply_extracted_fills(masked_texts, extracted_fills)

        attempts = 1
        while "" in perturbed_texts and attempts <= 10:
            failed_indices = [idx for idx, text in enumerate(perturbed_texts) if text == ""]
            retry_masked = [
                self.tokenize_and_mask(
                    texts[idx],
                    pct_words_masked=pct_words_masked,
                    span_length=span_length,
                    buffer_size=buffer_size,
                    ceil_pct=ceil_pct,
                )
                for idx in failed_indices
            ]
            retry_raw_fills = self.replace_masks(retry_masked)
            retry_extracted = self.extract_fills(retry_raw_fills)
            retry_texts = self.apply_extracted_fills(retry_masked, retry_extracted)
            for idx, retry_text in zip(failed_indices, retry_texts):
                perturbed_texts[idx] = retry_text
            attempts += 1

        return [text if text else original for text, original in zip(perturbed_texts, texts)]

    def perturb_texts(
        self,
        texts: Sequence[str],
        pct_words_masked: float,
        span_length: int,
        buffer_size: int,
        chunk_size: int = 20,
    ) -> List[str]:
        outputs: List[str] = []
        for start in range(0, len(texts), chunk_size):
            chunk = texts[start : start + chunk_size]
            outputs.extend(
                self.perturb_texts_once(
                    chunk,
                    pct_words_masked=pct_words_masked,
                    span_length=span_length,
                    buffer_size=buffer_size,
                )
            )
        return outputs


class DetectLLMFeatureExtractor:
    def __init__(
        self,
        scorer: CausalLMScorer,
        perturbation_generator: Optional[T5PerturbationGenerator] = None,
        n_perturbations: int = 5,
        pct_words_masked: float = 0.3,
        span_length: int = 2,
        buffer_size: int = 1,
        chunk_size: int = 20,
        seed: int = 42,
    ) -> None:
        self.scorer = scorer
        self.perturbation_generator = perturbation_generator
        self.n_perturbations = n_perturbations
        self.pct_words_masked = pct_words_masked
        self.span_length = span_length
        self.buffer_size = buffer_size
        self.chunk_size = chunk_size
        self.seed = seed

    def extract(self, text: str, include_npr: bool = True) -> Dict[str, Any]:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        base = self.scorer.score_text(text)
        mean_log_likelihood = base["mean_log_likelihood"]
        mean_rank = base["mean_rank"]
        mean_log_rank = base["mean_log_rank"]
        lrr = _safe_divide(-mean_log_likelihood, mean_log_rank)

        perturbation_scores: List[PerturbationScore] = []
        mean_perturbed_log_rank: Optional[float] = None
        npr: Optional[float] = None

        if include_npr:
            if self.perturbation_generator is None:
                raise ValueError("NPR requested but no perturbation generator is available.")
            perturbation_inputs = [base["text"] for _ in range(self.n_perturbations)]
            perturbed_texts = self.perturbation_generator.perturb_texts(
                perturbation_inputs,
                pct_words_masked=self.pct_words_masked,
                span_length=self.span_length,
                buffer_size=self.buffer_size,
                chunk_size=self.chunk_size,
            )

            for index, perturbed_text in enumerate(perturbed_texts):
                perturbed_score = self.scorer.score_text(perturbed_text)
                perturbation_scores.append(
                    PerturbationScore(
                        index=index,
                        text=perturbed_score["text"],
                        mean_log_rank=perturbed_score["mean_log_rank"],
                    )
                )

            perturbed_log_ranks = [score.mean_log_rank for score in perturbation_scores]
            mean_perturbed_log_rank = _mean(perturbed_log_ranks)
            npr = _safe_divide(mean_perturbed_log_rank, mean_log_rank)

        summary = DetectLLMSummary(
            total_tokens=len(base["token_scores"]),
            scored_tokens=len(base["token_scores"]),
            original_token_count=base["original_token_count"],
            effective_token_count=base["effective_token_count"],
            was_truncated=base["was_truncated"],
            mean_log_likelihood=mean_log_likelihood,
            mean_rank=mean_rank,
            mean_log_rank=mean_log_rank,
            lrr=lrr,
            n_perturbations_requested=self.n_perturbations if include_npr else 0,
            n_perturbations_used=len(perturbation_scores),
            mean_perturbed_log_rank=mean_perturbed_log_rank,
            npr=npr,
        )

        return {
            "method": "DetectLLM",
            "reference_repo": "mbzuai-nlp/DetectLLM",
            "reference_paper": "https://aclanthology.org/2023.findings-emnlp.827/",
            "reference_model": self.scorer.model_name_or_path,
            "perturbation_model": (
                self.perturbation_generator.model_name_or_path
                if self.perturbation_generator is not None
                else None
            ),
            "text": base["text"],
            "token_scores": base["token_scores"],
            "perturbation_scores": [asdict(score) for score in perturbation_scores],
            "summary": asdict(summary),
        }


def _load_text(args: argparse.Namespace) -> str:
    if args.text:
        return args.text
    if args.input_file:
        with open(args.input_file, "r", encoding="utf-8") as handle:
            return handle.read()
    raise ValueError("Please provide either `--text` or `--input-file`.")


def _pretty_print_summary(result: Dict[str, Any], stream: Any = sys.stderr) -> None:
    summary = result["summary"]
    print("Method:", result["method"], file=stream)
    print("Reference repo:", result["reference_repo"], file=stream)
    print("Reference model:", result["reference_model"], file=stream)
    print("Perturbation model:", result["perturbation_model"], file=stream)
    print("Scored tokens:", summary["scored_tokens"], "/", summary["total_tokens"], file=stream)
    print("Mean log-likelihood:", summary["mean_log_likelihood"], file=stream)
    print("Mean rank:", summary["mean_rank"], file=stream)
    print("Mean log-rank:", summary["mean_log_rank"], file=stream)
    print("LRR:", summary["lrr"], file=stream)
    print("Mean perturbed log-rank:", summary["mean_perturbed_log_rank"], file=stream)
    print("NPR:", summary["npr"], file=stream)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DetectLLM feature extraction with local Hugging Face models.")
    parser.add_argument("--text", type=str, help="Raw text to analyze.")
    parser.add_argument("--input-file", type=str, help="Path to a UTF-8 text file.")
    parser.add_argument("--output-file", type=str, help="Where to save the JSON result.")
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("DETECTLLM_MODEL", "gpt2"),
        help="Reference causal LM used to compute likelihood and rank.",
    )
    parser.add_argument(
        "--perturb-model",
        type=str,
        default=os.getenv("DETECTLLM_PERTURB_MODEL", "t5-small"),
        help="T5-style infilling model used for NPR perturbations.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=os.getenv("DETECTLLM_DEVICE", "auto"),
        help="`auto`, `cpu`, or `cuda`.",
    )
    parser.add_argument(
        "--skip-npr",
        action="store_true",
        help="Skip perturbation-based NPR computation and only compute log-likelihood, log-rank, and LRR.",
    )
    parser.add_argument("--n-perturbations", type=int, default=5, help="How many perturbations to average for NPR.")
    parser.add_argument("--pct-words-masked", type=float, default=0.3, help="Fraction of words to perturb.")
    parser.add_argument("--span-length", type=int, default=2, help="Word span length for each masked segment.")
    parser.add_argument("--buffer-size", type=int, default=1, help="Spacing buffer between masked spans.")
    parser.add_argument("--chunk-size", type=int, default=20, help="Perturbation batch size.")
    parser.add_argument("--mask-top-p", type=float, default=1.0, help="Top-p sampling for the T5 perturbation model.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for perturbations.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_argparser()
    args = parser.parse_args(argv)

    try:
        text = _load_text(args)
        scorer = CausalLMScorer(model_name_or_path=args.model, device=args.device)
        perturbation_generator = None
        if not args.skip_npr:
            perturbation_generator = T5PerturbationGenerator(
                model_name_or_path=args.perturb_model,
                device=args.device,
                mask_top_p=args.mask_top_p,
            )
        extractor = DetectLLMFeatureExtractor(
            scorer=scorer,
            perturbation_generator=perturbation_generator,
            n_perturbations=args.n_perturbations,
            pct_words_masked=args.pct_words_masked,
            span_length=args.span_length,
            buffer_size=args.buffer_size,
            chunk_size=args.chunk_size,
            seed=args.seed,
        )
        result = extractor.extract(text, include_npr=not args.skip_npr)
    except Exception as exc:
        print(f"DetectLLM extraction failed: {exc}", file=sys.stderr)
        return 1

    if args.output_file:
        with open(args.output_file, "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))

    print("", file=sys.stderr)
    _pretty_print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
