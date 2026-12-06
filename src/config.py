"""Shared configuration: paths, keyword dictionaries, label sets, currency maps."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW, LABELS, PROC = ROOT / "data" / "raw", ROOT / "data" / "labels", ROOT / "data" / "processed"
RES, FIG, TAB = ROOT / "results", ROOT / "results" / "figures", ROOT / "results" / "tables"
for p in (LABELS, PROC, FIG, TAB): p.mkdir(parents=True, exist_ok=True)

SEED = 42
TRUTH_START = "2025-01-01"          # hourly FX history from Yahoo starts ~Dec 2024

# --- zero-shot (open-source NLI model, runs on CPU, no API / no cost) -----------------------
ZS_MODEL = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"
POST_LABELS = {
    "trade_threat": "threatens tariffs or escalates a trade conflict",
    "trade_deal": "announces a trade deal or reduces tariffs",
    "mil_threat": "threatens military action or sanctions",
    "peace": "announces peace, a ceasefire or calmer relations",
    "fed_attack": "criticizes the Federal Reserve or demands lower interest rates",
    "other": "is about something else",
}
CB_LABELS = {
    "hawk": "argues for tighter monetary policy or worries about high inflation",
    "dove": "argues for easier monetary policy or worries about weak growth",
    "neutral": "is neutral or about something else",
}
FINBERT = "ProsusAI/finbert"

# --- transparent dictionary baselines (benchmark for the AI labels) --------------------------
ESC_WORDS = ["tariff", "tariffs", "sanction", "sanctions", "retaliat", "war", "attack", "strike", "bomb",
             "threat", "penalt", "100%", "25%", "50%", "ban", "terror", "invade", "massive", "crush"]
DEESC_WORDS = ["deal", "agreement", "peace", "ceasefire", "talks", "meeting", "reduce", "pause", "great call",
               "productive", "framework", "partnership", "friend", "relief", "exempt"]
HAWK_WORDS = ["inflation", "tighten", "tightening", "restrictive", "raise rates", "rate hike", "hike", "price stability",
              "upside risks", "overheating", "persistent", "second-round", "wage growth", "unanchored", "vigilan"]
DOVE_WORDS = ["accommodat", "easing", "cut rates", "rate cut", "lower rates", "downside risks", "slack", "weak demand",
              "recession", "unemployment", "stimulus", "disinflation", "below target", "subdued", "support the economy"]

# --- topic -> currency tags (weak, dictionary-based; used only for interpretation) ------------
TOPICS = {
    "china": ["china", "chinese", "xi ", "beijing", "yuan"],
    "canada": ["canada", "canadian", "carney", "trudeau"],
    "mexico": ["mexico", "mexican", "sheinbaum"],
    "europe": ["european union", " eu ", "europe", "germany", "france", "macron"],
    "japan": ["japan", "japanese", "yen"],
    "tariff": ["tariff", "reciprocal", "trade deal", "trade war", "duties", "import"],
    "fed": ["federal reserve", " fed ", "powell", "interest rate", "rates too high", "too late"],
    "war": ["iran", "israel", "russia", "ukraine", "putin", "hamas", "venezuela", "nuclear", "military"],
    "dollar": ["dollar", "currency", "devalu", "reserve currency", "brics"],
}

# --- FX conventions -----------------------------------------------------------------------
# sign = +1 if the pair is quoted as USD per 1 foreign unit (so pair UP => USD DOWN); handled in code.
USD_QUOTE = {"EURUSD": -1, "GBPUSD": -1, "AUDUSD": -1, "NZDUSD": -1,       # pair up = USD down
             "USDJPY": +1, "USDCHF": +1, "USDCAD": +1, "USDNOK": +1, "USDSEK": +1,
             "USDMXN": +1, "USDCNH": +1}
BASKET = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD"]     # broad-USD basket for the event study
G10 = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD", "USDNOK", "USDSEK"]  # + USD itself

# central bank (as it appears in the BIS speech description) -> G10 pair
CB_TO_PAIR = {
    "Federal Reserve": None,                      # USD is the numeraire
    "European Central Bank": "EURUSD", "Bank of England": "GBPUSD", "Bank of Japan": "USDJPY",
    "Swiss National Bank": "USDCHF", "Bank of Canada": "USDCAD", "Reserve Bank of Australia": "AUDUSD",
    "Reserve Bank of New Zealand": "NZDUSD", "Norges Bank": "USDNOK", "Sveriges Riksbank": "USDSEK",
}
CB_KEYS = {"Federal Reserve": "Federal Reserve", "European Central Bank": "European Central Bank",
           "Bank of England": "Bank of England", "Bank of Japan": "Bank of Japan",
           "Swiss National Bank": "Swiss National Bank", "Bank of Canada": "Bank of Canada",
           "Reserve Bank of Australia": "Reserve Bank of Australia",
           "Reserve Bank of New Zealand": "Reserve Bank of New Zealand",
           "Norges Bank": "Norges Bank", "Sveriges Riksbank": "Riksbank"}
