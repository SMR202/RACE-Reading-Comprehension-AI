"""Thin import-friendly wrapper for Model A inference."""

from src.model_a_train import ModelAInference, generate_questions_from_article

__all__ = ["ModelAInference", "generate_questions_from_article"]
