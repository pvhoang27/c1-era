import pandas as pd

# List of file names
files = [
    "AllTimeRankingByClub.csv",
    "AllTimeRankingByCountry.csv",
    "CoachesAppearDetails.csv",
    "CoachesAppearTotals.csv",
    "GoalStatsPerGroupRound.csv",
    "PlayerAppearDetails.csv",
    "PlayerAppearTotals.csv",
    "PlayerGoalDetails.csv",
    "PlayerGoalTotals.csv",
    "TopGoalScorer.csv"
]

# Read and display the head of each file
for file in files:
    print(f"File: {file}")
    try:
        df = pd.read_csv(file)
        print(df.head())
    except Exception as e:
        print(f"Error reading {file}: {e}")
    print("\n" + "="*50 + "\n")