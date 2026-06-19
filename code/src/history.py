import logging
from pathlib import Path
from src.config import USER_HISTORY_PATH
from src.schemas import UserHistoryRow
from src.io_utils import read_csv_rows

logger = logging.getLogger(__name__)

class UserHistoryLoader:
    def __init__(self, history_csv_path: Path = USER_HISTORY_PATH):
        self.history_csv_path = history_csv_path
        self.history_map: dict[str, UserHistoryRow] = {}
        self.load_history()

    def load_history(self) -> None:
        """
        Loads user_history.csv and builds lookup mapping.
        """
        if not self.history_csv_path.exists():
            logger.warning(f"User history file not found at {self.history_csv_path}")
            return

        try:
            rows = read_csv_rows(self.history_csv_path)
            for row in rows:
                user_id = row.get("user_id", "").strip()
                if not user_id:
                    continue
                
                history_row = UserHistoryRow(
                    user_id=user_id,
                    past_claim_count=int(row.get("past_claim_count", 0) or 0),
                    accept_claim=int(row.get("accept_claim", 0) or 0),
                    manual_review_claim=int(row.get("manual_review_claim", 0) or 0),
                    rejected_claim=int(row.get("rejected_claim", 0) or 0),
                    last_90_days_claim_count=int(row.get("last_90_days_claim_count", 0) or 0),
                    history_flags=row.get("history_flags", "none") or "none",
                    history_summary=row.get("history_summary", "")
                )
                self.history_map[user_id] = history_row
            logger.info(f"Loaded {len(self.history_map)} user history records.")
        except Exception as e:
            logger.error(f"Error loading user history CSV: {e}")
            raise e

    def get_user_history(self, user_id: str) -> UserHistoryRow:
        """
        Retrieves history for the user_id. If user doesn't exist, returns default empty history.
        """
        user_id_clean = user_id.strip()
        if user_id_clean in self.history_map:
            return self.history_map[user_id_clean]
        
        return UserHistoryRow(
            user_id=user_id_clean,
            past_claim_count=0,
            accept_claim=0,
            manual_review_claim=0,
            rejected_claim=0,
            last_90_days_claim_count=0,
            history_flags="none",
            history_summary="New user with no prior claim history"
        )
