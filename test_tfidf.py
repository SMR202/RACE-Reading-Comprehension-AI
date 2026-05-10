from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
print([w for w in ["two", "three", "four", "five"] if w in ENGLISH_STOP_WORDS])
