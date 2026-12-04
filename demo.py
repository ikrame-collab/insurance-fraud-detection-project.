"""Demo: analyse one claim.

Three ready-made scenarios:

    python demo.py --case normal       --image "<a 01-minor photo>"
    python demo.py --case review       --image "<a 03-severe photo>" --description "Just a tiny scratch."
    python demo.py --case insufficient             # no photo, no text, no data

Or a custom claim (uses the "review" claim data unless --case normal):

    python demo.py --image "data/raw/images/data3a/validation/03-severe/<file>.JPEG" \\
                   --description "My car was badly crushed in a head-on collision."
"""
import argparse
import json

from src.pipeline import Claim, analyze_claim

# Example claim based on fraud_oracle.csv that the Random Forest scores at about 23.5%
# (just above the 23% threshold), so the tabular agent flags it.
HIGH_RISK_TABULAR = {
    "Month": "Dec", "WeekOfMonth": 2, "DayOfWeek": "Monday", "Make": "Honda",
    "AccidentArea": "Urban", "DayOfWeekClaimed": "Tuesday", "MonthClaimed": "Dec",
    "WeekOfMonthClaimed": 2, "Sex": "Female", "MaritalStatus": "Single", "Age": 30,
    "Fault": "Policy Holder", "PolicyType": "Sedan - Collision", "VehicleCategory": "Sport",
    "VehiclePrice": "20000 to 29000", "RepNumber": 5, "Deductible": 400, "DriverRating": 1,
    "Days_Policy_Accident": "more than 30", "Days_Policy_Claim": "more than 30",
    "PastNumberOfClaims": "none", "AgeOfVehicle": "7 years", "AgeOfPolicyHolder": "26 to 30",
    "PoliceReportFiled": "No", "WitnessPresent": "No", "AgentType": "External",
    "NumberOfSuppliments": "none", "AddressChange_Claim": "no change",
    "NumberOfCars": "1 vehicle", "Year": 1995, "BasePolicy": "Collision",
}

# Row index 1433 (0-based) of fraud_oracle.csv: not fraud, fraud probability 0.0 for the model.
LOW_RISK_TABULAR = {
    "Month": "Jul", "WeekOfMonth": 4, "DayOfWeek": "Thursday", "Make": "Pontiac",
    "AccidentArea": "Urban", "DayOfWeekClaimed": "Thursday", "MonthClaimed": "Jul",
    "WeekOfMonthClaimed": 4, "Sex": "Male", "MaritalStatus": "Married", "Age": 33,
    "Fault": "Third Party", "PolicyType": "Sedan - Liability", "VehicleCategory": "Sport",
    "VehiclePrice": "20000 to 29000", "RepNumber": 5, "Deductible": 400, "DriverRating": 2,
    "Days_Policy_Accident": "more than 30", "Days_Policy_Claim": "more than 30",
    "PastNumberOfClaims": "1", "AgeOfVehicle": "5 years", "AgeOfPolicyHolder": "31 to 35",
    "PoliceReportFiled": "No", "WitnessPresent": "No", "AgentType": "External",
    "NumberOfSuppliments": "none", "AddressChange_Claim": "no change",
    "NumberOfCars": "1 vehicle", "Year": 1994, "BasePolicy": "Liability",
}

DEFAULT_DESCRIPTION = "The rear bumper has a small dent after a parking accident."


def build_claim(args) -> Claim:
    if args.case == "insufficient":
        # Nothing supplied: every agent reports "unavailable".
        return Claim("DEMO-INSUFFICIENT", None, None, None)
    tabular = LOW_RISK_TABULAR if args.case == "normal" else HIGH_RISK_TABULAR
    description = args.description or DEFAULT_DESCRIPTION
    return Claim(f"DEMO-{(args.case or 'custom').upper()}", description, args.image, tabular)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["normal", "review", "insufficient"], default=None,
                        help="ready-made scenario (see top of file)")
    parser.add_argument("--image", default=None, help="path to a photo of the damaged car")
    parser.add_argument("--description", default=None, help="text of the claim report")
    parser.add_argument("--json", action="store_true", help="also print the full JSON")
    args = parser.parse_args()

    result = analyze_claim(build_claim(args))

    print(f"\nDECISION: {result['decision']}")
    for title, items in (("Flags", result["flags"]), ("Notes", result["notes"])):
        if items:
            print(f"{title}:")
            for item in items:
                print("  -", item)
    print("\nEvidence:")
    for name, ev in result["evidence"].items():
        detail = ev.get("explanation", ["-"])[0] if ev.get("explanation") else "-"
        print(f"  {name:14s} [{ev['status']}] {detail}")
    if args.json:
        print("\nFull JSON:\n" + json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()