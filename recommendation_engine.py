
career_details = {
    "AI Researcher": {
        "skills": ["Python", "Machine Learning", "Deep Learning", "Mathematics"],
        "soft_skills": ["Research", "Problem Solving"]
    },
    "Deep Learning Engineer": {
        "skills": ["Python", "Deep Learning", "TensorFlow", "PyTorch"],
        "soft_skills": ["Problem Solving", "Analytical Thinking"]
    },
    "Machine Learning Engineer": {
        "skills": ["Python", "Machine Learning", "SQL", "Statistics"],
        "soft_skills": ["Problem Solving", "Communication"]
    },
    "Cybersecurity Analyst": {
        "skills": ["Networking", "Linux", "Python", "Security"],
        "soft_skills": ["Analytical Thinking", "Attention to Detail"]
    },
    "Ethical Hacker": {
        "skills": ["Linux", "Networking", "Python", "Penetration Testing"],
        "soft_skills": ["Problem Solving", "Critical Thinking"]
    },
    "Security Engineer": {
        "skills": ["Networking", "Cloud Security", "Linux", "Python"],
        "soft_skills": ["Problem Solving", "Communication"]
    },
    "Business Analyst": {
        "skills": ["SQL", "Excel", "Power BI", "Data Analysis"],
        "soft_skills": ["Communication", "Analytical Thinking"]
    },
    "Data Analyst": {
        "skills": ["Python", "SQL", "Excel", "Power BI"],
        "soft_skills": ["Analytical Thinking", "Communication"]
    },
    "Data Scientist": {
        "skills": ["Python", "SQL", "Statistics", "Machine Learning"],
        "soft_skills": ["Problem Solving", "Analytical Thinking"]
    },
    "Graphic Designer": {
        "skills": ["Photoshop", "Illustrator", "Canva", "Design"],
        "soft_skills": ["Creativity", "Communication"]
    },
    "Product Designer": {
        "skills": ["Figma", "UI Design", "UX Design", "Prototyping"],
        "soft_skills": ["Creativity", "Problem Solving"]
    },
    "UI/UX Designer": {
        "skills": ["Figma", "Wireframing", "Prototyping", "UI Design"],
        "soft_skills": ["Creativity", "Communication"]
    },
    "Business Manager": {
        "skills": ["Business Strategy", "Excel", "Leadership"],
        "soft_skills": ["Leadership", "Communication"]
    },
    "Operations Manager": {
        "skills": ["Operations", "Project Management", "Excel"],
        "soft_skills": ["Leadership", "Organization"]
    },
    "Project Manager": {
        "skills": ["Project Management", "Agile", "Jira"],
        "soft_skills": ["Leadership", "Communication"]
    },
    "Digital Marketing Specialist": {
        "skills": ["SEO", "Social Media", "Google Analytics"],
        "soft_skills": ["Creativity", "Communication"]
    },
    "Marketing Executive": {
        "skills": ["Marketing", "Sales", "Social Media"],
        "soft_skills": ["Communication", "Creativity"]
    },
    "SEO Analyst": {
        "skills": ["SEO", "Google Analytics", "Keyword Research"],
        "soft_skills": ["Analytical Thinking", "Attention to Detail"]
    },
    "Backend Developer": {
        "skills": ["Python", "Java", "SQL", "APIs"],
        "soft_skills": ["Problem Solving", "Analytical Thinking"]
    },
    "Frontend Developer": {
        "skills": ["HTML", "CSS", "JavaScript", "React"],
        "soft_skills": ["Creativity", "Problem Solving"]
    },
    "Full Stack Developer": {
        "skills": ["HTML", "CSS", "JavaScript", "Python", "SQL"],
        "soft_skills": ["Problem Solving", "Communication"]
    },
    "Software Engineer": {
        "skills": ["Python", "Java", "DSA", "SQL"],
        "soft_skills": ["Problem Solving", "Teamwork"]
    }
}


interest_mapping = {
    "AI/ML": [
        "AI Researcher",
        "Deep Learning Engineer",
        "Machine Learning Engineer"
    ],
    "Cybersecurity": [
        "Cybersecurity Analyst",
        "Ethical Hacker",
        "Security Engineer"
    ],
    "Data Science": [
        "Business Analyst",
        "Data Analyst",
        "Data Scientist"
    ],
    "Design": [
        "Graphic Designer",
        "Product Designer",
        "UI/UX Designer"
    ],
    "Management": [
        "Business Manager",
        "Operations Manager",
        "Project Manager"
    ],
    "Marketing": [
        "Digital Marketing Specialist",
        "Marketing Executive",
        "SEO Analyst"
    ],
    "Software Development": [
        "Backend Developer",
        "Frontend Developer",
        "Full Stack Developer",
        "Software Engineer"
    ]
}


def recommend_careers(interest, technical_skills, soft_skills):

    if interest not in interest_mapping:
        return []

    recommendations = []

    suitable_careers = interest_mapping[interest]

    for career in suitable_careers:

        details = career_details[career]

        technical_match = (
            set(technical_skills) & set(details["skills"])
        )

        soft_match = (
            set(soft_skills) & set(details["soft_skills"])
        )

        score = 5
        score += len(technical_match) * 2
        score += len(soft_match)

        recommendations.append({
            "Career": career,
            "Score": score,
            "Matching Technical Skills": sorted(technical_match),
            "Matching Soft Skills": sorted(soft_match)
        })

    recommendations.sort(
        key=lambda x: x["Score"],
        reverse=True
    )

    return recommendations


if __name__ == "__main__":

    test_interests = [
        "AI/ML",
        "Cybersecurity",
        "Data Science",
        "Design",
        "Management",
        "Marketing",
        "Software Development"
    ]

    for interest in test_interests:

        results = recommend_careers(
            interest,
            ["Python", "SQL", "JavaScript"],
            ["Problem Solving", "Communication"]
        )

        print("\n================================")
        print("INTEREST:", interest)
        print("================================")

        for result in results:
            print(
                result["Career"],
                "- Score:",
                result["Score"]
            )
