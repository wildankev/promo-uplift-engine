"""Project paths, dataset sources, and experiment constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hillstrom.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

DATA_URLS = [
    "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
    "https://raw.githubusercontent.com/W-Tran/uplift-modelling/master/data/hillstrom/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
]

RANDOM_STATE = 42
TEST_SIZE = 0.30

EXPECTED_COLUMNS = [
    "recency",
    "history_segment",
    "history",
    "mens",
    "womens",
    "zip_code",
    "newbie",
    "channel",
    "segment",
    "visit",
    "conversion",
    "spend",
]

EXPECTED_ROW_COUNT = 64000

ZIP_CATEGORIES = ["Rural", "Suburban", "Urban"]
CHANNEL_CATEGORIES = ["Multichannel", "Phone", "Web"]

ARM_MAPPING = {
    "No E-Mail": "control",
    "Mens E-Mail": "mens_email",
    "Womens E-Mail": "womens_email",
}
