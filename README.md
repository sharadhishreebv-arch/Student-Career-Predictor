# Student Career Predictor 🎓

An AI-based web application that helps students explore suitable career paths based on their interests and skills.

## 🌟 Features

- **Dashboard:** Overview of the application and career options.
- **Career Predictor:** Predicts suitable career paths using a Machine Learning model.
- **Career Insights:** Explore career descriptions, responsibilities, required skills, and project ideas.
- **Learning Roadmap:** Interactive checklist to track learning progress.
- **Skill Gap Analyzer:** Identify skills to improve for a selected career.
- **Model Evaluation:** View model performance and evaluation metrics.
- **AI Career Chatbot:** Ask questions about careers, skills, projects, and placements.

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- Matplotlib
- Scikit-learn
- Joblib
- Groq API

## 📂 Project Structure

```text
StudentCareerPredictor/
│
├── app.py
├── career_mapping.py
├── recommendation_engine.py
├── train_model.py
├── career_model.pkl
├── Career_Path_Dataset_with_Career.csv
├── student_data.csv
├── analyze_dataset.py
├── check_career_relationships.py
├── generate_dataset.py
├── inspect_dataset.py
├── test_baseline.py
├── test_features.py
├── test_groq.py
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sharadhishreebv-arch/Student-Career-Predictor.git
```

### 2. Open the project folder

```bash
cd StudentCareerPredictor
```

### 3. Install required libraries

```bash
pip install streamlit pandas matplotlib scikit-learn joblib groq
```

### 4. Configure the Groq API key

Create a file named `.streamlit/secrets.toml` and add:

```toml
GROQ_API_KEY = "YOUR_GROQ_API_KEY"
```

Never upload your API key to GitHub.

### 5. Run the application

```bash
python -m streamlit run app.py
```

## 🤖 Machine Learning

The application uses a Random Forest Classification model to predict suitable career paths based on student interests.

## 🎯 Objective

To help students understand different career opportunities, identify skill gaps, and follow structured learning roadmaps to prepare for their future careers.

## 👩‍💻 Project

**Student Career Predictor**

Developed as an academic project in Computer Science and Engineering (AI & ML).