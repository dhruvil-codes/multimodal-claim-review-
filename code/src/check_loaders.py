import sys
from pathlib import Path

# Add the code directory to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.history import UserHistoryLoader
from src.evidence_requirements import EvidenceRequirementsLoader

def main():
    print("=== Checking Data Loaders ===")
    
    # 1. Check User History Loader
    print("\nLoading User History...")
    history_loader = UserHistoryLoader()
    num_users = len(history_loader.history_map)
    print(f"Successfully loaded {num_users} user history records.")
    
    assert num_users == 47, f"Expected 47 users, got {num_users}"
    print("[OK] User history count matches expected 47 data rows (48 rows including header)!")
    
    # Test lookups
    print("\nTesting user lookups:")
    user_001_hist = history_loader.get_user_history("user_001")
    print(f"- user_001: past_claims={user_001_hist.past_claim_count}, accepted={user_001_hist.accept_claim}, rejected={user_001_hist.rejected_claim}, flags='{user_001_hist.history_flags}', summary='{user_001_hist.history_summary}'")
    
    user_005_hist = history_loader.get_user_history("user_005")
    print(f"- user_005: past_claims={user_005_hist.past_claim_count}, accepted={user_005_hist.accept_claim}, rejected={user_005_hist.rejected_claim}, flags='{user_005_hist.history_flags}', summary='{user_005_hist.history_summary}'")

    user_new_hist = history_loader.get_user_history("user_nonexistent")
    print(f"- user_nonexistent (fallback): past_claims={user_new_hist.past_claim_count}, flags='{user_new_hist.history_flags}', summary='{user_new_hist.history_summary}'")

    # 2. Check Evidence Requirements Loader
    print("\nLoading Evidence Requirements...")
    requirements_loader = EvidenceRequirementsLoader()
    num_rules = len(requirements_loader.requirements)
    print(f"Successfully loaded {num_rules} evidence requirements.")
    
    assert num_rules == 11, f"Expected 11 requirements, got {num_rules}"
    print("[OK] Evidence requirements count matches expected 11 rules!")
    
    # Test keyword matching
    print("\nTesting requirement keyword matching:")
    
    reqs_car_dent = requirements_loader.get_requirements_for_claim("car", "My rear bumper has a major dent and scrape", has_multiple_images=False)
    print(f"- Claim: car, 'My rear bumper has a major dent and scrape', multi_image=False")
    print(f"  Matched {len(reqs_car_dent)} rules:")
    for r in reqs_car_dent:
        print(f"    * {r.requirement_id}: {r.applies_to} -> {r.minimum_image_evidence[:60]}...")
        
    reqs_laptop_screen = requirements_loader.get_requirements_for_claim("laptop", "Screen is cracked and displays bad colors", has_multiple_images=True)
    print(f"- Claim: laptop, 'Screen is cracked and displays bad colors', multi_image=True")
    print(f"  Matched {len(reqs_laptop_screen)} rules:")
    for r in reqs_laptop_screen:
        print(f"    * {r.requirement_id}: {r.applies_to} -> {r.minimum_image_evidence[:60]}...")

    reqs_package_contents = requirements_loader.get_requirements_for_claim("package", "The item inside the box was missing when opened", has_multiple_images=True)
    print(f"- Claim: package, 'The item inside the box was missing when opened', multi_image=True")
    print(f"  Matched {len(reqs_package_contents)} rules:")
    for r in reqs_package_contents:
        print(f"    * {r.requirement_id}: {r.applies_to} -> {r.minimum_image_evidence[:60]}...")
        
    print("\n=== All Loader Checks Passed Successfully! ===")

if __name__ == "__main__":
    main()
