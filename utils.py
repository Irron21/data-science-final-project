def get_description(category):
    """Helper function to return dynamic feedback based on the predicted class."""
    if "Cat 1" in category:
        return "Elite level! Your power profile suggests you are competitive at the highest amateur levels."
    elif "Cat 2" in category:
        return "Advanced rider. You have strong fitness but might need specific interval work to reach Elite."
    elif "Cat 3" in category:
        return (
            "Intermediate. You have a solid base. Focus on raising your FTP to move up."
        )
    elif "Cat 4" in category:
        return "Novice. Great starting point, consistent base miles will see you progress quickly."
    else:
        return "Beginner. Keep building your base miles and enjoying the ride!"


def get_phenotype_description(phenotype):
    if phenotype == "Sprinter":
        return "Massive 5-second power output. You excel in bunch sprints and explosive accelerations, but might struggle on long, sustained climbs."
    elif phenotype == "Puncheur":
        return "High 1-minute to 5-minute power. You are built for rolling terrain, sharp, steep climbs, and aggressive breakaways."
    elif phenotype == "Climber / All-Rounder":
        return "High aerobic capacity (VO2 Max) relative to your FTP. You perform well on longer climbs and have a balanced overall profile."
    elif phenotype == "Time Trialist / Endurance":
        return "A flat power curve indicating immense aerobic engine efficiency. This is the ideal physiological profile for completing a 200km Audax efficiently, maintaining a strong, steady pace over extreme distances without fatiguing."
    return ""
