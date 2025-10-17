# Personalized Food Nutrition Recommendation System

## Overview
A personalized AI-powered **Food Nutrition Recommendation System** built using **Python, Scikit-learn, and Gradio**.  
It analyzes nutritional data and user profiles to generate customized meal recommendations for goals like **weight loss**, **muscle gain**, or **maintenance**.  
The system uses **cosine similarity**, **BMR/TDEE-based personalization**, and **rule-based filtering** to suggest meals, nutrients, and healthy alternatives through an interactive interface.

---

## Features
- **Cosine Similarity Recommendations:** Suggests foods with similar nutritional composition.  
- **Goal-Based Suggestions:** Tailored food lists for weight loss, muscle gain, or maintenance.  
- **Nutrient Filtering:** Recommends items based on nutrient thresholds (e.g., high protein, low fat).  
- **Meal-Type Planner:** Suggests balanced options for breakfast, lunch, dinner, or snacks.  
- **Personalized Meal Plans:** Uses BMR & TDEE values to design one-day meal plans.  
- **Healthy Substitutions:** Finds nutritionally similar but healthier alternatives.  
- **Interactive Gradio Interface:** User-friendly web app for instant recommendations.

---

## Tech Stack
**Programming Language:**  
- Python  

**Libraries:**  
- pandas – data manipulation and preprocessing  
- numpy – numerical computations  
- scikit-learn – normalization and cosine similarity  
- gradio – interactive user interface  

**Algorithms Used:**  
- Cosine Similarity (content-based filtering)  
- Rule-based Nutrient Logic  
- Mifflin-St Jeor Equation for BMR & TDEE Estimation  

---

## System Workflow
1. **Data Preprocessing:** Cleans and normalizes the nutrition dataset.  
2. **Feature Selection:** Selects relevant features like calories, fat, protein, carbs, etc.  
3. **Similarity Calculation:** Uses cosine similarity to compare foods nutritionally.  
4. **Goal-Based Logic:** Generates goal-oriented or nutrient-filtered recommendations.  
5. **Personalization:** Calculates user-specific BMR and TDEE for tailored meal plans.  
6. **Gradio Interface:** Displays interactive recommendations and meal plans.  

---

## 📂 Project Structure
├── personalized_food_nutrition_recsystem.py
├── nutrition.csv
├── README.md
└── **requirements.txt**
pandas
numpy
scikit-learn
gradio
matplotlib

---

## 💻 How to Run

### Option 1: Run on Google Colab
1. Upload your files (`personalized_food_nutrition_recsystem.py` and `nutrition.csv`) to Colab.  
2. Install dependencies:
   ```python
   !pip install pandas numpy scikit-learn gradio
git clone https://github.com/itsayali1012/Personalized-Food-Nutrition-Recommendation-System.git
cd Personalized-Food-Nutrition-Recommendation-System
pip install -r requirements.txt
python personalized_food_nutrition_recsystem.py

