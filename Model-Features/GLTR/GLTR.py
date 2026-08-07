"""
GLTR feature extraction with a local GPT-2 backend.

This file implements the core backend logic used by the original
`HendrikStrobelt/detecting-fake-text` project, adapted into a standalone
script for your `Model-Features` workflow.

What this method computes
1. Token rank:
   For each observed token in the input text, compute the rank of that token
   in the model's next-token distribution.
2. Token probability:
   Compute the conditional probability of the observed token under the model.
3. Local uncertainty:
   Compute statistics such as top-k entropy and the ratio between the observed
   token probability and the top-1 probability.

What the result means
1. If many tokens fall into very low-rank buckets such as top-10, the text is
   following highly preferred model continuations more often.
2. If the rank distribution is more spread out, the text is less locally
   predictable under the reference model.
3. This is an analysis feature, not a standalone authenticity classifier.

Relation to the original GLTR repository
1. The original backend returns `bpe_strings`, `real_topk`, and `pred_topk`.
2. This file keeps the same core outputs and adds `token_stats` and `summary`
   so the results are easier to use in downstream analysis.
3. The implementation is intentionally close to the original GPT-2 backend.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


DEFAULT_BUCKETS = (10, 100, 1000)


@dataclass
class TokenCandidate:
    token: str
    logprob: float
    prob: float


@dataclass
class TokenStat:
    position: int
    token: str
    logprob: Optional[float]
    prob: Optional[float]
    rank: Optional[int]
    rank_bucket: str
    top10_entropy: Optional[float]
    frac_of_top1: Optional[float]
    top_candidates: List[TokenCandidate]


@dataclass
class GLTRSummary:
    total_tokens: int
    scored_tokens: int
    unresolved_tokens: int
    bucket_counts: Dict[str, int]
    bucket_fractions: Dict[str, float]
    mean_rank: Optional[float]
    median_rank: Optional[float]
    mean_logprob: Optional[float]
    mean_top10_entropy: Optional[float]
    mean_frac_of_top1: Optional[float]


def _bucket_rank(rank: Optional[int], buckets: Sequence[int]) -> str:
    if rank is None:
        return "unresolved"
    if rank < buckets[0]:
        return f"top_{buckets[0]}"
    if rank < buckets[1]:
        return f"top_{buckets[1]}"
    if rank < buckets[2]:
        return f"top_{buckets[2]}"
    return f">{buckets[2]}"


def _normalize_probs(probs: Sequence[float]) -> List[float]:
    total = sum(probs)
    if total <= 0:
        return [0.0 for _ in probs]
    return [p / total for p in probs]


def _entropy(probs: Sequence[float]) -> Optional[float]:
    if not probs:
        return None
    normalized = _normalize_probs(probs)
    return -sum(p * math.log(p) for p in normalized if p > 0)


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    dense = [v for v in values if v is not None]
    if not dense:
        return None
    return statistics.fmean(dense)


def _median(values: Sequence[Optional[float]]) -> Optional[float]:
    dense = [v for v in values if v is not None]
    if not dense:
        return None
    return statistics.median(dense)


class LocalGPT2Scorer:
    """
    Local GPT-2 scorer following the original GLTR backend logic.
    """

    def __init__(
        self,
        model_name_or_path: str = "gpt2",
        device: str = "auto",
    ) -> None:
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name_or_path)
        self.model = GPT2LMHeadModel.from_pretrained(model_name_or_path)
        self.model.to(self.device)
        self.model.eval()

        bos = self.tokenizer.bos_token
        if bos is None:
            bos = self.tokenizer.eos_token
        self.start_token = self.tokenizer(bos, return_tensors="pt").data["input_ids"][0]

    def postprocess(self, token: str) -> str:
        with_space = False
        with_break = False

        if token.startswith("Ġ"):
            with_space = True
            token = token[1:]
        elif token.startswith("â"):
            token = " "
        elif token.startswith("Ċ"):
            token = " "
            with_break = True

        token = "-" if token.startswith("â") else token
        token = "“" if token.startswith("ľ") else token
        token = "”" if token.startswith("Ŀ") else token
        token = "'" if token.startswith("Ļ") else token

        if with_space:
            token = "\u0120" + token
        if with_break:
            token = "\u010A" + token

        return token

    def check_probabilities(self, text: str, topk: int = 40) -> Dict[str, Any]:
        token_ids = self.tokenizer(text, return_tensors="pt").data["input_ids"][0]
        token_ids = torch.cat([self.start_token, token_ids])
        model_input = token_ids.unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(model_input)

        all_logits = output.logits[0, :-1, :].detach()
        all_probs = torch.softmax(all_logits, dim=1)

        targets = token_ids[1:]
        sorted_preds = torch.argsort(all_probs, dim=1, descending=True).cpu()

        real_topk_pos = [
            int((sorted_preds[i] == targets[i].item()).nonzero(as_tuple=True)[0][0].item())
            for i in range(targets.shape[0])
        ]
        real_topk_probs = all_probs[
            torch.arange(targets.shape[0], device=all_probs.device),
            targets.to(all_probs.device),
        ].detach().cpu().tolist()

        real_topk = list(zip(real_topk_pos, real_topk_probs))

        bpe_strings = self.tokenizer.convert_ids_to_tokens(token_ids[:])
        bpe_strings = [self.postprocess(token) for token in bpe_strings]

        topk_prob_values, topk_prob_inds = torch.topk(all_probs, k=topk, dim=1)
        pred_topk = [
            list(
                zip(
                    self.tokenizer.convert_ids_to_tokens(topk_prob_inds[i]),
                    topk_prob_values[i].detach().cpu().tolist(),
                )
            )
            for i in range(targets.shape[0])
        ]
        pred_topk = [
            [(self.postprocess(token), prob) for token, prob in pred]
            for pred in pred_topk
        ]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "bpe_strings": bpe_strings,
            "real_topk": real_topk,
            "pred_topk": pred_topk,
        }


class GLTRFeatureExtractor:
    def __init__(
        self,
        scorer: LocalGPT2Scorer,
        pred_topk: int = 40,
        entropy_k: int = 10,
        buckets: Sequence[int] = DEFAULT_BUCKETS,
    ) -> None:
        if len(buckets) != 3:
            raise ValueError("`buckets` must contain exactly three thresholds.")
        self.scorer = scorer
        self.pred_topk = pred_topk
        self.entropy_k = entropy_k
        self.buckets = tuple(buckets)

    def check_probabilities(self, text: str) -> Dict[str, Any]:
        payload = self.scorer.check_probabilities(text, topk=self.pred_topk)
        token_stats = self._build_token_stats(payload)
        summary = self._build_summary(token_stats)

        return {
            "method": "GLTR",
            "reference_repo": "HendrikStrobelt/detecting-fake-text",
            "reference_model": "local_gpt2",
            "bpe_strings": payload["bpe_strings"],
            "real_topk": payload["real_topk"],
            "pred_topk": payload["pred_topk"],
            "token_stats": [asdict(stat) for stat in token_stats],
            "summary": asdict(summary),
        }

    def _build_token_stats(self, payload: Dict[str, Any]) -> List[TokenStat]:
        token_stats: List[TokenStat] = []
        tokens = payload["bpe_strings"][1:]
        real_topk = payload["real_topk"]
        pred_topk = payload["pred_topk"]

        for position, token in enumerate(tokens):
            rank, prob = real_topk[position]
            candidates = [
                TokenCandidate(
                    token=candidate_token,
                    logprob=math.log(candidate_prob) if candidate_prob > 0 else float("-inf"),
                    prob=candidate_prob,
                )
                for candidate_token, candidate_prob in pred_topk[position]
            ]

            entropy_candidates = candidates[: self.entropy_k]
            topk_entropy = _entropy([candidate.prob for candidate in entropy_candidates])

            top1_prob = candidates[0].prob if candidates else None
            frac_of_top1 = None
            if prob is not None and top1_prob and top1_prob > 0:
                frac_of_top1 = prob / top1_prob

            token_stats.append(
                TokenStat(
                    position=position,
                    token=token,
                    logprob=math.log(prob) if prob and prob > 0 else None,
                    prob=prob,
                    rank=rank,
                    rank_bucket=_bucket_rank(rank, self.buckets),
                    top10_entropy=topk_entropy,
                    frac_of_top1=frac_of_top1,
                    top_candidates=candidates,
                )
            )

        return token_stats

    def _build_summary(self, token_stats: Sequence[TokenStat]) -> GLTRSummary:
        bucket_keys = [
            f"top_{self.buckets[0]}",
            f"top_{self.buckets[1]}",
            f"top_{self.buckets[2]}",
            f">{self.buckets[2]}",
            "unresolved",
        ]
        bucket_counts = {key: 0 for key in bucket_keys}
        for stat in token_stats:
            bucket_counts[stat.rank_bucket] += 1

        total = len(token_stats)
        scored = total - bucket_counts["unresolved"]
        fractions = {
            key: (value / total if total else 0.0)
            for key, value in bucket_counts.items()
        }

        return GLTRSummary(
            total_tokens=total,
            scored_tokens=scored,
            unresolved_tokens=bucket_counts["unresolved"],
            bucket_counts=bucket_counts,
            bucket_fractions=fractions,
            mean_rank=_mean([float(stat.rank) if stat.rank is not None else None for stat in token_stats]),
            median_rank=_median([float(stat.rank) if stat.rank is not None else None for stat in token_stats]),
            mean_logprob=_mean([stat.logprob for stat in token_stats]),
            mean_top10_entropy=_mean([stat.top10_entropy for stat in token_stats]),
            mean_frac_of_top1=_mean([stat.frac_of_top1 for stat in token_stats]),
        )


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
    print("Scored tokens:", summary["scored_tokens"], "/", summary["total_tokens"], file=stream)
    print("Bucket counts:", json.dumps(summary["bucket_counts"], ensure_ascii=False), file=stream)
    print("Bucket fractions:", json.dumps(summary["bucket_fractions"], ensure_ascii=False), file=stream)
    print("Mean rank:", summary["mean_rank"], file=stream)
    print("Median rank:", summary["median_rank"], file=stream)
    print("Mean logprob:", summary["mean_logprob"], file=stream)
    print("Mean top10 entropy:", summary["mean_top10_entropy"], file=stream)
    print("Mean frac_of_top1:", summary["mean_frac_of_top1"], file=stream)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GLTR feature extraction with local GPT-2.")
    parser.add_argument("--text", type=str, help="Raw text to analyze.")
    parser.add_argument("--input-file", type=str, help="Path to a UTF-8 text file.")
    parser.add_argument("--output-file", type=str, help="Where to save the JSON result.")
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("GLTR_MODEL", "gpt2"),
        help="Local model name or path. `gpt2` matches the original GLTR backend most closely.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=os.getenv("GLTR_DEVICE", "auto"),
        help="`auto`, `cpu`, or `cuda`.",
    )
    parser.add_argument(
        "--pred-topk",
        type=int,
        default=40,
        help="How many top candidates to keep per token.",
    )
    parser.add_argument(
        "--entropy-k",
        type=int,
        default=10,
        help="How many top candidates to use for top-k entropy.",
    )
    parser.add_argument("--bucket-1", type=int, default=DEFAULT_BUCKETS[0], help="First rank bucket threshold.")
    parser.add_argument("--bucket-2", type=int, default=DEFAULT_BUCKETS[1], help="Second rank bucket threshold.")
    parser.add_argument("--bucket-3", type=int, default=DEFAULT_BUCKETS[2], help="Third rank bucket threshold.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_argparser()
    args = parser.parse_args(argv)

    try:
        text = _load_text(args)
        scorer = LocalGPT2Scorer(
            model_name_or_path=args.model,
            device=args.device,
        )
        extractor = GLTRFeatureExtractor(
            scorer=scorer,
            pred_topk=args.pred_topk,
            entropy_k=args.entropy_k,
            buckets=(args.bucket_1, args.bucket_2, args.bucket_3),
        )
        result = extractor.check_probabilities(text)
    except Exception as exc:
        print(f"GLTR extraction failed: {exc}", file=sys.stderr)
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
