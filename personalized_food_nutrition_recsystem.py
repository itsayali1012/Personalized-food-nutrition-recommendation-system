!pip install pandas numpy scikit-learn matplotlib seaborn
!pip install gradio
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
import seaborn as sns
import matplotlib.pyplot as plt
import gradio as gr

# Load dataset
df = pd.read_csv('/content/nutrition.csv')

# Preview data
df.head()
df.info()
df.describe()
df.isnull().sum()
# Fill missing numeric values with mean
df.fillna(df.mean(numeric_only=True), inplace=True)

# Drop duplicates if any
df.drop_duplicates(inplace=True)

# Display cleaned dataset
df.head()
# Step 6: Feature Selection

selected_features = [
    'calories',
    'protein',
    'total_fat',
    'carbohydrate',
    'fiber',
    'saturated_fat',
    'monounsaturated_fatty_acids',
    'polyunsaturated_fatty_acids',
    'cholesterol',
    'sodium',
    'folate',
    'choline',
    'water'
]

# Ensure the columns exist in the dataset
df = df[['name'] + [col for col in selected_features if col in df.columns]]

# Clean and convert selected features to numeric
for col in selected_features:
    if col in df.columns:
        # Remove units and convert to numeric, coercing errors to NaN
        df[col] = df[col].astype(str).str.replace('[a-zA-Z ]', '', regex=True)
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Fill any NaNs created by coercion with the mean of the column
df.fillna(df.mean(numeric_only=True), inplace=True)


# Normalize numeric features for fair comparison
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(df[selected_features])

from sklearn.metrics.pairwise import cosine_similarity
similarity = cosine_similarity(scaled_features)

def recommend_food(food_name, similarity_matrix, df, num_recommendations=5):
    """
    Recommends similar food items based on cosine similarity.

    Args:
        food_name (str): The name of the food item to get recommendations for.
        similarity_matrix (np.ndarray): The cosine similarity matrix.
        df (pd.DataFrame): The original DataFrame with food names.
        num_recommendations (int): The number of recommendations to provide.

    Returns:
        pd.DataFrame: A DataFrame containing the recommended food items and their similarity scores.
    """
    # Get the index of the food item
    try:
        food_index = df[df['name'].str.contains(food_name, case=False, na=False)].index[0]
    except IndexError:
        return f"Food item '{food_name}' not found in the database."

    # Get the similarity scores for the food item
    similarity_scores = list(enumerate(similarity_matrix[food_index]))

    # Sort the food items based on similarity scores
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

    # Get the top recommendations (excluding the item itself)
    top_recommendations_indices = [i[0] for i in similarity_scores[1:num_recommendations + 1]]

    # Get the recommended food items and their similarity scores
    recommendations = df.iloc[top_recommendations_indices][['name']].copy()
    recommendations['similarity_score'] = [score[1] for score in similarity_scores[1:num_recommendations + 1]]

    return recommendations

# Example usage:
recommendations = recommend_food('pecans', similarity, df)
display(recommendations)
# Step 7: Function to Recommend Nutritionally Similar Foods

def recommend_food(food_name, top_n=5):
    if food_name not in df['name'].values:
        print(f"'{food_name}' not found in dataset.")
        return
    index = df[df['name'] == food_name].index[0]
    scores = list(enumerate(similarity[index]))
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

    print(f"\nFoods nutritionally similar to '{food_name}':\n")
    for i, score in sorted_scores:
        print(f"{df.iloc[i]['name']}  |  Similarity Score: {round(score, 3)}")

# Step 9: Goal-Based Recommendations

def goal_based_recommendation(goal, top_n=5):
    goal = goal.lower()
    if goal == 'weight loss':
        subset = df.sort_values(by=['calories', 'total_fat', 'saturated_fat'], ascending=[True, True, True]).head(top_n)
    elif goal == 'muscle gain':
        subset = df.sort_values(by=['protein'], ascending=False).head(top_n)
    elif goal == 'maintenance':
        subset = df[(df['calories'].between(150, 400)) & (df['protein'].between(5, 20))].sample(min(top_n, len(df)))
    else:
        print("Goal not recognized. Please choose: 'weight loss', 'muscle gain', or 'maintenance'.")
        return

    print(f"\nTop {top_n} foods recommended for '{goal.title()}':\n")
    print(subset[['name', 'calories', 'protein', 'total_fat', 'fiber', 'sodium']])

# Feature selection (refined for accuracy)
selected_features = [
    'calories', 'protein', 'total_fat', 'carbohydrate', 'fiber',
    'saturated_fat','monounsaturated_fatty_acids','polyunsaturated_fatty_acids',
    'cholesterol','sodium','folate','choline','water'
]

df_features = df[['name'] + [col for col in selected_features if col in df.columns]]

# Normalize numeric features
scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(df_features[selected_features])

# Compute cosine similarity
similarity = cosine_similarity(scaled_features)

# Food-based recommendation
def recommend_food(food_name, dietary_preference='unknown', top_n=5, daily_needs=None):
    # Filter DataFrame based on dietary preference
    if dietary_preference.lower() == 'vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'vegetarian'].copy()
    elif dietary_preference.lower() == 'non-vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'non-vegetarian'].copy()
    else:
        filtered_df = df_features.copy()

    # Find the index of the food item using case-insensitive partial match
    food_indices = filtered_df[filtered_df['name'].str.contains(food_name, case=False, na=False)].index

    if food_indices.empty:
        return pd.DataFrame([{'Recommendation': f"'{food_name}' not found in the dataset for the selected dietary preference."}])

    # Use the first matching index
    food_index = food_indices[0]


    # Re-calculate similarity for the filtered subset
    if not filtered_df.empty:
        scaler = MinMaxScaler()
        scaled_filtered_features = scaler.fit_transform(filtered_df[selected_features])
        filtered_similarity = cosine_similarity(scaled_filtered_features)

        # Get the similarity scores for the food item using the index in the filtered_df
        # Need to get the relative index within the filtered_df
        filtered_index_in_subset = filtered_df.index.get_loc(food_index)
        scores = list(enumerate(filtered_similarity[filtered_index_in_subset]))


        # No direct use of daily_needs in similarity for this basic approach,
        # but could be used to adjust scores or filter later if needed.

        sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

        recommendations_list = []
        for i, score in sorted_scores:
            # Get the original index from the filtered_df based on the sorted index
            original_row_index = filtered_df.iloc[i].name
            food = filtered_df.loc[original_row_index, 'name']
            calories = filtered_df.loc[original_row_index, 'calories']
            protein = filtered_df.loc[original_row_index, 'protein']
            fat = filtered_df.loc[original_row_index, 'total_fat']
            recommendations_list.append({'Food Name': food, 'Calories': calories, 'Protein (g)': protein, 'Fat (g)': fat, 'Similarity Score': round(score, 3)})

        return pd.DataFrame(recommendations_list)
    else:
        return pd.DataFrame([{'Recommendation': f"No data available for the selected dietary preference."}])


# Goal-based recommendation
def goal_based_recommendation(goal, dietary_preference='unknown', top_n=5, daily_needs=None):
    goal = goal.lower()

    # Filter DataFrame based on dietary preference
    if dietary_preference.lower() == 'vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'vegetarian'].copy()
    elif dietary_preference.lower() == 'non-vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'non-vegetarian'].copy()
    else:
        filtered_df = df_features.copy()

    if filtered_df.empty:
         return pd.DataFrame([{'Recommendation': f"No data available for the selected dietary preference."}])

    # Adjust logic based on daily_needs
    if goal == 'weight loss':
        # Prioritize lower calorie and fat, potentially considering daily TDEE
        if daily_needs and 'tdee' in daily_needs:
             # Refined approach: Filter for lower calorie dense foods with reasonable protein and fiber
             target_calories = daily_needs['tdee'] * 0.7 / 3 # Aim for a caloric deficit per meal
             subset = filtered_df[(filtered_df['calories'] < target_calories) & (filtered_df['protein'] > daily_needs['protein_grams'] * 0.1) & (filtered_df['fiber'] > 1)].sort_values(by=['calories','total_fat'], ascending=[True,True]).head(top_n)
        else:
            # Default weight loss logic
            subset = filtered_df[(filtered_df['calories'] < 300) & (filtered_df['protein'] > 5) & (filtered_df['fiber'] > 2)].sort_values(by=['calories','total_fat','saturated_fat'], ascending=[True,True,True]).head(top_n)
    elif goal == 'muscle gain':
        # Prioritize higher protein, potentially relative to daily protein needs
        if daily_needs and 'protein_grams' in daily_needs:
            # Sort by protein content relative to daily need (per 100g serving) and higher calories
            subset = filtered_df.copy()
            subset['protein_ratio'] = subset['protein'] / daily_needs['protein_grams'] # Simple ratio per 100g
            subset = subset.sort_values(by=['protein_ratio', 'protein', 'calories'], ascending=[False, False, False]).head(top_n)
            subset = subset.drop(columns=['protein_ratio']) # Drop helper column
        else:
            # Default muscle gain logic
            subset = filtered_df.sort_values(by=['protein', 'calories'], ascending=[False, False]).head(top_n)
    elif goal == 'maintenance':
        # Find foods that fit within a balanced macro profile relative to daily needs
        if daily_needs:
             # Simple approach: find foods close to a fraction of daily needs (e.g., 1/3 for a meal)
             target_protein = daily_needs['protein_grams'] / 3
             target_carbs = daily_needs['carbs_grams'] / 3
             target_fat = daily_needs['fat_grams'] / 3
             # Calculate a score based on proximity to target macros (lower score is better)
             subset = filtered_df.copy()
             subset['maintenance_score'] = abs(subset['protein'] - target_protein) + abs(subset['carbohydrate'] - target_carbs) + abs(subset['total_fat'] - target_fat)
             subset = subset.sort_values(by=['maintenance_score']).head(top_n)
             subset = subset.drop(columns=['maintenance_score']) # Drop helper column
        else:
            # Default maintenance logic
            subset = filtered_df[(filtered_df['calories'].between(150,400)) & (filtered_df['protein'].between(5,20))].sample(min(top_n,len(filtered_df)))
    else:
        return pd.DataFrame([{"Recommendation": "Goal not recognized. Please choose: 'weight loss', 'muscle gain', or 'maintenance'."}])

    if subset.empty:
         return pd.DataFrame([{'Recommendation': f"No food found matching the criteria for '{goal.title()}' in the selected dietary preference."}])


    recommendations_list = []
    for i in subset.index:
        food = filtered_df.loc[i, 'name']
        calories = filtered_df.loc[i, 'calories']
        protein = filtered_df.loc[i, 'protein']
        fat = filtered_df.loc[i, 'total_fat']
        recommendations_list.append({'Food Name': food, 'Calories': calories, 'Protein (g)': protein, 'Fat (g)': fat})

    return pd.DataFrame(recommendations_list)


# Nutrient-based recommendation
def nutrient_based_recommendation(nutrient, min_value=None, max_value=None, dietary_preference='unknown', top_n=5, daily_needs=None):
    """
    Recommends food items based on specified nutrient ranges, dietary preference, and daily needs.
    Daily needs are not directly used in filtering but could be used for context or sorting refinement.

    Args:
        nutrient (str): The nutrient to filter by (e.g., 'protein', 'calories').
        min_value (float, optional): Minimum value for the nutrient. Defaults to None.
        max_value (float, optional): Maximum value for the nutrient. Defaults to None.
        dietary_preference (str, optional): 'Vegetarian', 'Non-Vegetarian', or 'All'. Defaults to 'unknown'.
        top_n (int, optional): Number of recommendations. Defaults to 5.
        daily_needs (dict, optional): Dictionary containing personalized daily nutritional needs. Defaults to None.


    Returns:
        pd.DataFrame: A DataFrame of recommended food items with their details.
    """
    if nutrient not in selected_features:
        return pd.DataFrame([{'Recommendation': f"Nutrient '{nutrient}' not recognized. Please choose from: {', '.join(selected_features)}"}])

    # Filter DataFrame based on dietary preference
    if dietary_preference.lower() == 'vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'vegetarian'].copy()
    elif dietary_preference.lower() == 'non-vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'non-vegetarian'].copy()
    else:
        filtered_df = df_features.copy()

    if filtered_df.empty:
        return pd.DataFrame([{'Recommendation': f"No data available for the selected dietary preference."}])

    # Filter based on nutrient range
    if min_value is not None:
        filtered_df = filtered_df[filtered_df[nutrient] >= min_value]
    if max_value is not None:
        filtered_df = filtered_df[filtered_df[nutrient] <= max_value]

    if filtered_df.empty:
        return pd.DataFrame([{'Recommendation': f"No food found matching the criteria for {nutrient} in the selected dietary preference."}])

    # For nutrient-based, sort by the nutrient (descending if max is not set, ascending if min is not set)
    if min_value is not None and max_value is None:
         subset = filtered_df.sort_values(by=[nutrient], ascending=False).head(top_n)
    elif max_value is not None and min_value is None:
         subset = filtered_df.sort_values(by=[nutrient], ascending=True).head(top_n)
    elif min_value is not None and max_value is not None:
         # If both min and max are set, sort by proximity to the middle of the range or simply take top/bottom based on range focus
         # For simplicity here, let's sort by the nutrient itself
         subset = filtered_df.sort_values(by=[nutrient]).head(top_n) # or .tail(top_n) depending on goal, here we take the lowest in range

    else: # No range specified, just sort by the nutrient
         subset = filtered_df.sort_values(by=[nutrient], ascending=False).head(top_n)


    recommendations_list = []
    for i in subset.index:
        food = filtered_df.loc[i, 'name']
        calories = filtered_df.loc[i, 'calories']
        protein = filtered_df.loc[i, 'protein']
        fat = filtered_df.loc[i, 'total_fat']
        nutrient_value = filtered_df.loc[i, nutrient]
        recommendations_list.append({'Food Name': food, nutrient: nutrient_value, 'Calories': calories, 'Protein (g)': protein, 'Fat (g)': fat})

    return pd.DataFrame(recommendations_list)


def meal_type_recommendation(meal_type, dietary_preference='unknown', top_n=5, daily_needs=None):
    """
    Recommends food items suitable for a specific meal type and dietary preference, considering daily needs.
    Daily needs can be used to refine filtering or sorting for meal types.

    Args:
        meal_type (str): The meal type ('breakfast', 'lunch', 'dinner', 'snack').
        dietary_preference (str, optional): 'Vegetarian', 'Non-Vegetarian', or 'All'. Defaults to 'unknown'.
        top_n (int, optional): Number of recommendations. Defaults to 5.
        daily_needs (dict, optional): Dictionary containing personalized daily nutritional needs. Defaults to None.


    Returns:
        pd.DataFrame: A DataFrame of recommended food items with their details.
    """
    meal_type = meal_type.lower()
    if meal_type not in ['breakfast', 'lunch', 'dinner', 'snack']:
        return pd.DataFrame([{"Recommendation": "Meal type not recognized. Please choose: 'breakfast', 'lunch', 'dinner', or 'snack'."}])

    # Filter DataFrame based on dietary preference
    if dietary_preference.lower() == 'vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'vegetarian'].copy()
    elif dietary_preference.lower() == 'non-vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'non-vegetarian'].copy()
    else:
        filtered_df = df_features.copy()

    if filtered_df.empty:
        return pd.DataFrame([{'Recommendation': f"No data available for the selected dietary preference."}])

    # Simple rule-based approach for meal types, potentially adjusted by daily_needs
    if meal_type == 'breakfast':
        # High carb, moderate protein, lower fat - adjust based on daily needs if available
        if daily_needs:
             target_carbs = daily_needs['carbs_grams'] / 4 # Aim for a quarter of daily carbs
             target_protein = daily_needs['protein_grams'] / 4 # Aim for a quarter of daily protein
             subset = filtered_df[(filtered_df['carbohydrate'] > target_carbs * 0.5) & (filtered_df['protein'].between(target_protein * 0.5, target_protein * 1.5)) & (filtered_df['total_fat'] < daily_needs['fat_grams'] / 4 * 1.5)]
        else:
            subset = filtered_df[(filtered_df['carbohydrate'] > 10) & (filtered_df['protein'].between(3, 15)) & (filtered_df['total_fat'] < 15)]
    elif meal_type == 'lunch':
        # Balanced - moderate protein, carbs, fat - adjust based on daily needs if available
        if daily_needs:
             target_protein = daily_needs['protein_grams'] / 3 # Aim for a third of daily protein
             target_carbs = daily_needs['carbs_grams'] / 3 # Aim for a third of daily carbs
             target_fat = daily_needs['fat_grams'] / 3 # Aim for a third of daily fat
             subset = filtered_df[(filtered_df['protein'].between(target_protein * 0.7, target_protein * 1.3)) & (filtered_df['carbohydrate'].between(target_carbs * 0.7, target_carbs * 1.3)) & (filtered_df['total_fat'].between(target_fat * 0.7, target_fat * 1.3))]
        else:
            subset = filtered_df[(filtered_df['protein'].between(10, 30)) & (filtered_df['carbohydrate'].between(15, 40)) & (filtered_df['total_fat'].between(5, 20))]
    elif meal_type == 'dinner':
        # Higher protein, lower carb/fat (generally) - adjust based on daily needs if available
         if daily_needs:
             target_protein = daily_needs['protein_grams'] / 3 # Aim for a third of daily protein
             subset = filtered_df[(filtered_df['protein'] > target_protein * 0.8) & (filtered_df['carbohydrate'] < daily_needs['carbs_grams'] / 3 * 1.2) & (filtered_df['total_fat'] < daily_needs['fat_grams'] / 3 * 1.2)]
         else:
             subset = filtered_df[(filtered_df['protein'] > 15) & (filtered_df['carbohydrate'] < 30) & (filtered_df['total_fat'] < 25)]
    elif meal_type == 'snack':
        # Lower calories, balanced macros - adjust based on daily needs if available
        if daily_needs:
            max_calories = daily_needs['tdee'] * 0.15 # Aim for max 15% of TDEE for a snack
            subset = filtered_df[(filtered_df['calories'] < max_calories) & (filtered_df['protein'] > daily_needs['protein_grams'] * 0.05)] # Some protein is good for snacks
        else:
            subset = filtered_df[(filtered_df['calories'] < 250) & (filtered_df['protein'] > 2)]


    if subset.empty:
        return pd.DataFrame([{'Recommendation': f"No food found matching the criteria for '{meal_type}' in the selected dietary preference."}])

    # Sort by a relevant metric or sample
    if meal_type == 'breakfast':
        subset = subset.sort_values(by=['carbohydrate', 'calories'], ascending=[False, True]).head(top_n)
    elif meal_type == 'lunch':
        subset = subset.sort_values(by=['calories'], ascending=True).head(top_n)
    elif meal_type == 'dinner':
        subset = subset.sort_values(by=['protein', 'calories'], ascending=[False, True]).head(top_n)
    elif meal_type == 'snack':
        subset = subset.sort_values(by=['calories'], ascending=True).head(top_n)


    recommendations_list = []
    for i in subset.index:
        food = filtered_df.loc[i, 'name']
        calories = filtered_df.loc[i, 'calories']
        protein = filtered_df.loc[i, 'protein']
        fat = filtered_df.loc[i, 'total_fat']
        recommendations_list.append({'Food Name': food, 'Calories': calories, 'Protein (g)': protein, 'Fat (g)': fat})

    return pd.DataFrame(recommendations_list)

# Test the new functions
print("Nutrient-based recommendations (High Protein, All):")
display(nutrient_based_recommendation(nutrient='protein', min_value=30, dietary_preference='All', top_n=5))

print("\nNutrient-based recommendations (Low Calories, Vegetarian):")
display(nutrient_based_recommendation(nutrient='calories', max_value=50, dietary_preference='Vegetarian', top_n=5))

print("\nMeal-type recommendations (Breakfast, Non-Vegetarian):")
display(meal_type_recommendation(meal_type='breakfast', dietary_preference='Non-Vegetarian', top_n=5))

print("\nMeal-type recommendations (Snack, All):")
display(meal_type_recommendation(meal_type='snack', dietary_preference='All', top_n=5))

df_features['dietary_preference'] = 'unknown'

vegetarian_keywords = ['vegetable', 'fruit', 'nut', 'seed', 'grain', 'bean', 'tofu', 'lentil', 'plant-based', 'vegetarian', 'vegan', 'soy', 'almond', 'oat', 'rice', 'wheat', 'corn', 'potato', 'tomato', 'broccoli', 'spinach', 'carrot', 'apple', 'banana', 'berry', 'citrus']
non_vegetarian_keywords = ['beef', 'chicken', 'pork', 'lamb', 'fish', 'seafood', 'turkey', 'meat', 'poultry', 'egg', 'dairy', 'cheese', 'milk', 'butter', 'yogurt', 'gelatin', 'broth']

for index, row in df_features.iterrows():
    food_name = row['name'].lower()
    is_vegetarian = False
    is_non_vegetarian = False

    for keyword in vegetarian_keywords:
        if keyword in food_name:
            is_vegetarian = True
            break

    for keyword in non_vegetarian_keywords:
        if keyword in food_name:
            is_non_vegetarian = True
            break

    if is_vegetarian and not is_non_vegetarian:
        df_features.loc[index, 'dietary_preference'] = 'vegetarian'
    elif is_non_vegetarian and not is_vegetarian:
        df_features.loc[index, 'dietary_preference'] = 'non-vegetarian'

display(df_features[['name', 'dietary_preference']].head())

def estimate_daily_needs(bmr, activity_level_factor=1.55):
    """
    Estimates Total Daily Energy Expenditure (TDEE) and macronutrient needs.

    Args:
        bmr (float): Basal Metabolic Rate.
        activity_level_factor (float): Factor representing activity level.

    Returns:
        dict: A dictionary containing TDEE and estimated macronutrient needs in grams.
              Returns None if BMR is invalid.
    """
    if bmr is None or bmr <= 0:
        print("Invalid BMR provided for daily needs estimation.")
        return None

    # Calculate TDEE
    tdee = bmr * activity_level_factor

    # Estimate macronutrient needs based on standard percentages (example ranges)
    # Using percentages for a balanced diet as a starting point
    protein_percentage = 0.25 # 25% of TDEE
    carbs_percentage = 0.50   # 50% of TDEE
    fat_percentage = 0.25     # 25% of TDEE

    # Convert percentages to calories
    protein_calories = tdee * protein_percentage
    carbs_calories = tdee * carbs_percentage
    fat_calories = tdee * fat_percentage

    # Convert calories to grams (Protein: 4 cal/g, Carbs: 4 cal/g, Fat: 9 cal/g)
    protein_grams = protein_calories / 4
    carbs_grams = carbs_calories / 4
    fat_grams = fat_calories / 9

    return {
        'tdee': tdee,
        'protein_grams': protein_grams,
        'carbs_grams': carbs_grams,
        'fat_grams': fat_grams
    }

# Test the function with sample BMR values from previous step
print("Test Case 1: Using BMR from Male, 30 years, 70 kg, 175 cm (BMR: 1648.75)")
bmi1, bmr1 = calculate_bmi_bmr(gender='Male', age=30, weight_kg=70, height_cm=175) # Assuming calculate_bmi_bmr is defined in a previous cell
daily_needs1 = estimate_daily_needs(bmr1)
print(f"Daily Needs: {daily_needs1}")

print("\nTest Case 2: Using BMR from Female, 25 years, 60 kg, 163 cm (BMR: 1332.75)")
bmi2, bmr2 = calculate_bmi_bmr(gender='Female', age=25, weight_kg=60, height_cm=163) # Assuming calculate_bmi_bmr is defined in a previous cell
daily_needs2 = estimate_daily_needs(bmr2)
print(f"Daily Needs: {daily_needs2}")

print("\nTest Case 3: Invalid BMR")
bmi3, bmr3 = calculate_bmi_bmr(gender='Male', age=40, weight_kg=80, height_cm=0) # Assuming calculate_bmi_bmr is defined in a previous cell
daily_needs3 = estimate_daily_needs(bmr3)
print(f"Daily Needs: {daily_needs3}")

# Food-based recommendation
def recommend_food(food_name, dietary_preference='unknown', top_n=5, daily_needs=None):
    # Filter DataFrame based on dietary preference
    if dietary_preference.lower() == 'vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'vegetarian'].copy()
    elif dietary_preference.lower() == 'non-vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'non-vegetarian'].copy()
    else:
        filtered_df = df_features.copy()

    # Find the index of the food item using case-insensitive partial match
    food_indices = filtered_df[filtered_df['name'].str.contains(food_name, case=False, na=False)].index

    if food_indices.empty:
        return pd.DataFrame([{'Recommendation': f"'{food_name}' not found in the dataset for the selected dietary preference."}])

    # Use the first matching index
    food_index = food_indices[0]


    # Re-calculate similarity for the filtered subset
    if not filtered_df.empty:
        scaler = MinMaxScaler()
        scaled_filtered_features = scaler.fit_transform(filtered_df[selected_features])
        filtered_similarity = cosine_similarity(scaled_filtered_features)

        # Get the similarity scores for the food item using the index in the filtered_df
        # Need to get the relative index within the filtered_df
        filtered_index_in_subset = filtered_df.index.get_loc(food_index)
        scores = list(enumerate(filtered_similarity[filtered_index_in_subset]))


        # No direct use of daily_needs in similarity for this basic approach,
        # but could be used to adjust scores or filter later if needed.

        sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

        recommendations_list = []
        for i, score in sorted_scores:
            # Get the original index from the filtered_df based on the sorted index
            original_row_index = filtered_df.iloc[i].name
            food = filtered_df.loc[original_row_index, 'name']
            calories = filtered_df.loc[original_row_index, 'calories']
            protein = filtered_df.loc[original_row_index, 'protein']
            fat = filtered_df.loc[original_row_index, 'total_fat']
            recommendations_list.append({'Food Name': food, 'Calories': calories, 'Protein (g)': protein, 'Fat (g)': fat, 'Similarity Score': round(score, 3)})

        return pd.DataFrame(recommendations_list)
    else:
        return pd.DataFrame([{'Recommendation': f"No data available for the selected dietary preference."}])


# Goal-based recommendation
def goal_based_recommendation(goal, dietary_preference='unknown', top_n=5, daily_needs=None):
    goal = goal.lower()

    # Filter DataFrame based on dietary preference
    if dietary_preference.lower() == 'vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'vegetarian'].copy()
    elif dietary_preference.lower() == 'non-vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'non-vegetarian'].copy()
    else:
        filtered_df = df_features.copy()

    if filtered_df.empty:
         return pd.DataFrame([{'Recommendation': f"No data available for the selected dietary preference."}])

    # Adjust logic based on daily_needs
    if goal == 'weight loss':
        # Prioritize lower calorie and fat, potentially considering daily TDEE
        if daily_needs and 'tdee' in daily_needs:
             # Simple approach: find foods with calories significantly lower than TDEE/meals per day
             # Assuming 3 meals: target calories per serving is TDEE / (activity factor * meals)
             target_calories_per_serving = daily_needs['tdee'] / (1.55 * 3) # Assuming average activity and 3 meals
             subset = filtered_df[filtered_df['calories'] < target_calories_per_serving].sort_values(by=['calories','total_fat'], ascending=[True,True]).head(top_n)
        else:
            subset = filtered_df.sort_values(by=['calories','total_fat','saturated_fat'], ascending=[True,True,True]).head(top_n)
    elif goal == 'muscle gain':
        # Prioritize higher protein, potentially relative to daily protein needs
        if daily_needs and 'protein_grams' in daily_needs:
            # Sort by protein content relative to daily need (per 100g serving)
            subset = filtered_df.copy()
            subset['protein_ratio'] = subset['protein'] / daily_needs['protein_grams'] # Simple ratio per 100g
            subset = subset.sort_values(by=['protein_ratio', 'protein'], ascending=[False, False]).head(top_n)
            subset = subset.drop(columns=['protein_ratio']) # Drop helper column
        else:
            subset = filtered_df.sort_values(by=['protein'], ascending=False).head(top_n)
    elif goal == 'maintenance':
        # Find foods that fit within a balanced macro profile relative to daily needs
        if daily_needs:
             # Simple approach: find foods close to a fraction of daily needs (e.g., 1/3 for a meal)
             target_protein = daily_needs['protein_grams'] / 3
             target_carbs = daily_needs['carbs_grams'] / 3
             target_fat = daily_needs['fat_grams'] / 3
             # Calculate a score based on proximity to target macros (lower score is better)
             subset = filtered_df.copy()
             subset['maintenance_score'] = abs(subset['protein'] - target_protein) + abs(subset['carbohydrate'] - target_carbs) + abs(subset['total_fat'] - target_fat)
             subset = subset.sort_values(by=['maintenance_score']).head(top_n)
             subset = subset.drop(columns=['maintenance_score']) # Drop helper column
        else:
            # Add a check to prevent sampling from an empty DataFrame
            if not filtered_df[(filtered_df['calories'].between(150,400)) & (filtered_df['protein'].between(5,20))].empty:
                 subset = filtered_df[(filtered_df['calories'].between(150,400)) & (filtered_df['protein'].between(5,20))].sample(min(top_n,len(filtered_df[(filtered_df['calories'].between(150,400)) & (filtered_df['protein'].between(5,20))])))
            else:
                 return pd.DataFrame([{'Recommendation': f"No food found matching the criteria for '{goal.title()}' in the selected dietary preference."}])

    else:
        return pd.DataFrame([{"Recommendation": "Goal not recognized. Please choose: 'weight loss', 'muscle gain', or 'maintenance'."}])

    if subset.empty:
         return pd.DataFrame([{'Recommendation': f"No food found matching the criteria for '{goal.title()}' in the selected dietary preference."}])


    recommendations_list = []
    for i in subset.index:
        food = filtered_df.loc[i, 'name']
        calories = filtered_df.loc[i, 'calories']
        protein = filtered_df.loc[i, 'protein']
        fat = filtered_df.loc[i, 'total_fat']
        recommendations_list.append({'Food Name': food, 'Calories': calories, 'Protein (g)': protein, 'Fat (g)': fat})

    return pd.DataFrame(recommendations_list)


# Nutrient-based recommendation
def nutrient_based_recommendation(nutrient, min_value=None, max_value=None, dietary_preference='unknown', top_n=5, daily_needs=None):
    """
    Recommends food items based on specified nutrient ranges, dietary preference, and daily needs.
    Daily needs are not directly used in filtering but could be used for context or sorting refinement.

    Args:
        nutrient (str): The nutrient to filter by (e.g., 'protein', 'calories').
        min_value (float, optional): Minimum value for the nutrient. Defaults to None.
        max_value (float, optional): Maximum value for the nutrient. Defaults to None.
        dietary_preference (str, optional): 'Vegetarian', 'Non-Vegetarian', or 'All'. Defaults to 'unknown'.
        top_n (int, optional): Number of recommendations. Defaults to 5.
        daily_needs (dict, optional): Dictionary containing personalized daily nutritional needs. Defaults to None.


    Returns:
        pd.DataFrame: A DataFrame of recommended food items with their details.
    """
    if nutrient not in selected_features:
        return pd.DataFrame([{'Recommendation': f"Nutrient '{nutrient}' not recognized. Please choose from: {', '.join(selected_features)}"}])

    # Filter DataFrame based on dietary preference
    if dietary_preference.lower() == 'vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'vegetarian'].copy()
    elif dietary_preference.lower() == 'non-vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'non-vegetarian'].copy()
    else:
        filtered_df = df_features.copy()

    if filtered_df.empty:
        return pd.DataFrame([{'Recommendation': f"No data available for the selected dietary preference."}])

    # Filter based on nutrient range
    if min_value is not None:
        filtered_df = filtered_df[filtered_df[nutrient] >= min_value]
    if max_value is not None:
        filtered_df = filtered_df[filtered_df[nutrient] <= max_value]

    if filtered_df.empty:
        return pd.DataFrame([{'Recommendation': f"No food found matching the criteria for {nutrient} in the selected dietary preference."}])

    # For nutrient-based, sort by the nutrient (descending if max is not set, ascending if min is not set)
    if min_value is not None and max_value is None:
         subset = filtered_df.sort_values(by=[nutrient], ascending=False).head(top_n)
    elif max_value is not None and min_value is None:
         subset = filtered_df.sort_values(by=[nutrient], ascending=True).head(top_n)
    elif min_value is not None and max_value is not None:
         # If both min and max are set, sort by proximity to the middle of the range or simply take top/bottom based on range focus
         # For simplicity here, let's sort by the nutrient itself
         subset = filtered_df.sort_values(by=[nutrient]).head(top_n) # or .tail(top_n) depending on goal, here we take the lowest in range

    else: # No range specified, just sort by the nutrient
         subset = filtered_df.sort_values(by=[nutrient], ascending=False).head(top_n)


    recommendations_list = []
    for i in subset.index:
        food = filtered_df.loc[i, 'name']
        calories = filtered_df.loc[i, 'calories']
        protein = filtered_df.loc[i, 'protein']
        fat = filtered_df.loc[i, 'total_fat']
        nutrient_value = filtered_df.loc[i, nutrient]
        recommendations_list.append({'Food Name': food, nutrient: nutrient_value, 'Calories': calories, 'Protein (g)': protein, 'Fat (g)': fat})

    return pd.DataFrame(recommendations_list)


def meal_type_recommendation(meal_type, dietary_preference='unknown', top_n=5, daily_needs=None):
    """
    Recommends food items suitable for a specific meal type and dietary preference, considering daily needs.
    Daily needs can be used to refine filtering or sorting for meal types.

    Args:
        meal_type (str): The meal type ('breakfast', 'lunch', 'dinner', 'snack').
        dietary_preference (str, optional): 'Vegetarian', 'Non-Vegetarian', or 'All'. Defaults to 'unknown'.
        top_n (int, optional): Number of recommendations. Defaults to 5.
        daily_needs (dict, optional): Dictionary containing personalized daily nutritional needs. Defaults to None.


    Returns:
        pd.DataFrame: A DataFrame of recommended food items with their details.
    """
    meal_type = meal_type.lower()
    if meal_type not in ['breakfast', 'lunch', 'dinner', 'snack']:
        return pd.DataFrame([{"Recommendation": "Meal type not recognized. Please choose: 'breakfast', 'lunch', 'dinner', or 'snack'."}])

    # Filter DataFrame based on dietary preference
    if dietary_preference.lower() == 'vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'vegetarian'].copy()
    elif dietary_preference.lower() == 'non-vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'non-vegetarian'].copy()
    else:
        filtered_df = df_features.copy()

    if filtered_df.empty:
        return pd.DataFrame([{'Recommendation': f"No data available for the selected dietary preference."}])

    # Simple rule-based approach for meal types, potentially adjusted by daily_needs
    # Modified filtering criteria to be less strict for smaller datasets
    if meal_type == 'breakfast':
        # High carb, moderate protein, lower fat - adjust based on daily needs if available
        if daily_needs:
             target_carbs = daily_needs['carbs_grams'] / 4 # Aim for a quarter of daily carbs
             target_protein = daily_needs['protein_grams'] / 4 # Aim for a quarter of daily protein
             # Relaxed filtering for dummy data
             subset = filtered_df[(filtered_df['carbohydrate'] > target_carbs * 0.1) & (filtered_df['protein'].between(target_protein * 0.1, target_protein * 2.0)) & (filtered_df['total_fat'] < daily_needs['fat_grams'] / 4 * 2.0)]
        else:
            # Relaxed filtering for dummy data
            subset = filtered_df[(filtered_df['carbohydrate'] > 5) & (filtered_df['protein'].between(1, 20)) & (filtered_df['total_fat'] < 20)]
    elif meal_type == 'lunch':
        # Balanced - moderate protein, carbs, fat - adjust based on daily needs if available
        if daily_needs:
             target_protein = daily_needs['protein_grams'] / 3 # Aim for a third of daily protein
             target_carbs = daily_needs['carbs_grams'] / 3 # Aim for a third of daily carbs
             target_fat = daily_needs['fat_grams'] / 3 # Aim for a third of daily fat
             # Relaxed filtering for dummy data
             subset = filtered_df[(filtered_df['protein'].between(target_protein * 0.5, target_protein * 1.5)) & (filtered_df['carbohydrate'].between(target_carbs * 0.5, target_carbs * 1.5)) & (filtered_df['total_fat'].between(target_fat * 0.5, target_fat * 1.5))]
        else:
            # Relaxed filtering for dummy data
            subset = filtered_df[(filtered_df['protein'].between(5, 35)) & (filtered_df['carbohydrate'].between(10, 50)) & (filtered_df['total_fat'].between(3, 25))]
    elif meal_type == 'dinner':
        # Higher protein, lower carb/fat (generally) - adjust based on daily needs if available
         if daily_needs:
             target_protein = daily_needs['protein_grams'] / 3 # Aim for a third of daily protein
             # Relaxed filtering for dummy data
             subset = filtered_df[(filtered_df['protein'] > target_protein * 0.5) & (filtered_df['carbohydrate'] < daily_needs['carbs_grams'] / 3 * 1.5) & (filtered_df['total_fat'] < daily_needs['fat_grams'] / 3 * 1.5)]
         else:
             # Relaxed filtering for dummy data
             subset = filtered_df[(filtered_df['protein'] > 10) & (filtered_df['carbohydrate'] < 40) & (filtered_df['total_fat'] < 30)]
    elif meal_type == 'snack':
        # Lower calories, balanced macros - adjust based on daily needs if available
        if daily_needs:
            max_calories = daily_needs['tdee'] * 0.2 # Aim for max 20% of TDEE for a snack (relaxed)
            # Relaxed filtering for dummy data
            subset = filtered_df[(filtered_df['calories'] < max_calories) & (filtered_df['protein'] > daily_needs['protein_grams'] * 0.02)] # Some protein is good for snacks (relaxed)
        else:
            # Relaxed filtering for dummy data
            subset = filtered_df[(filtered_df['calories'] < 300) & (filtered_df['protein'] > 1)]


    if subset.empty:
        return pd.DataFrame([{'Recommendation': f"No food found matching the criteria for '{meal_type}' in the selected dietary preference."}])

    # Sort by a relevant metric or sample
    if meal_type == 'breakfast':
        subset = subset.sort_values(by=['carbohydrate', 'calories'], ascending=[False, True]).head(top_n)
    elif meal_type == 'lunch':
        subset = subset.sort_values(by=['calories'], ascending=True).head(top_n)
    elif meal_type == 'dinner':
        subset = subset.sort_values(by=['protein', 'calories'], ascending=[False, True]).head(top_n)
    elif meal_type == 'snack':
        subset = subset.sort_values(by=['calories'], ascending=True).head(top_n)


    recommendations_list = []
    for i in subset.index:
        food = filtered_df.loc[i, 'name']
        calories = filtered_df.loc[i, 'calories']
        protein = filtered_df.loc[i, 'protein']
        fat = filtered_df.loc[i, 'total_fat']
        recommendations_list.append({'Food Name': food, 'Calories': calories, 'Protein (g)': protein, 'Fat (g)': fat})

    return pd.DataFrame(recommendations_list)


# Test the functions with sample daily needs
sample_daily_needs = {'tdee': 2500, 'protein_grams': 150, 'carbs_grams': 300, 'fat_grams': 80}

print("Food-based recommendations (Pecans, All, with sample daily needs):")
display(recommend_food('pecans', dietary_preference='All', top_n=5, daily_needs=sample_daily_needs))

print("\nGoal-based recommendations (Muscle Gain, Non-Vegetarian, with sample daily needs):")
display(goal_based_recommendation('muscle gain', dietary_preference='Non-Vegetarian', top_n=5, daily_needs=sample_daily_needs))

print("\nNutrient-based recommendations (High Protein, All, with sample daily needs):")
display(nutrient_based_recommendation(nutrient='protein', min_value=30, dietary_preference='All', top_n=5, daily_needs=sample_daily_needs))

print("\nMeal-type recommendations (Breakfast, Vegetarian, with sample daily needs):")
display(meal_type_recommendation(meal_type='breakfast', dietary_preference='Vegetarian', top_n=5, daily_needs=sample_daily_needs))

print("\nFood-based recommendations (Pecans, All, no daily needs):")
display(recommend_food('pecans', dietary_preference='All', top_n=5, daily_needs=None))

print("\nGoal-based recommendations (Muscle Gain, Non-Vegetarian, no daily needs):")
display(goal_based_recommendation('muscle gain', dietary_preference='Non-Vegetarian', top_n=5, daily_needs=None))

print("\nNutrient-based recommendations (High Protein, All, no daily needs):")
display(nutrient_based_recommendation(nutrient='protein', min_value=30, dietary_preference='All', top_n=5, daily_needs=None))

print("\nMeal-type recommendations (Breakfast, Vegetarian, no daily needs):")
display(meal_type_recommendation(meal_type='breakfast', dietary_preference='Vegetarian', top_n=5, daily_needs=None))

def generate_meal_plan(goal, dietary_preference='unknown', daily_needs=None):
    """
    Generates a one-day meal plan (Breakfast, Lunch, Dinner) based on user goal and dietary preference.

    Args:
        goal (str): The user's fitness goal ('weight loss', 'muscle gain', 'maintenance').
        dietary_preference (str, optional): 'Vegetarian', 'Non-Vegetarian', or 'All'. Defaults to 'unknown'.
        daily_needs (dict, optional): Dictionary containing personalized daily nutritional needs. Defaults to None.

    Returns:
        str: A formatted string representing the one-day meal plan or an error message.
    """
    goal_lower = goal.lower()
    if goal_lower not in ['weight loss', 'muscle gain', 'maintenance']:
        return f"Goal '{goal}' not recognized. Please choose: 'weight loss', 'muscle gain', or 'maintenance'."

    meal_plan_output = f"Generating meal plan for '{goal.title()}' ({dietary_preference.title()}):\n\n"

    meal_types = ['breakfast', 'lunch', 'dinner']
    meal_recommendations = {}

    for meal_type in meal_types:
        # Get recommendations for each meal type
        recommendations_df = meal_type_recommendation(
            meal_type=meal_type,
            dietary_preference=dietary_preference,
            top_n=1, # Get only one recommendation per meal
            daily_needs=daily_needs # daily_needs can be used within meal_type_recommendation's goal logic
        )

        # Check if recommendations were found and format the output
        if not recommendations_df.empty and 'Recommendation' not in recommendations_df.columns:
            # Assuming meal_type_recommendation returns a DataFrame with 'Food Name', 'Calories', 'Protein (g)', 'Fat (g)'
            food_item = recommendations_df.iloc[0]
            meal_recommendations[meal_type] = (
                f"{food_item['Food Name']} "
                f"(Calories: {food_item['Calories']:.0f}, "
                f"Protein: {food_item['Protein (g)']:.1f}g, "
                f"Fat: {food_item['Fat (g)']:.1f}g)"
            )
        else:
             # Handle case where no recommendation is found for a specific meal
             recommendation_message = recommendations_df.iloc[0]['Recommendation'] if not recommendations_df.empty else f"No recommendation found for {meal_type.title()}."
             meal_recommendations[meal_type] = recommendation_message


    meal_plan_output += f"Breakfast: {meal_recommendations.get('breakfast', 'Not available')}\n"
    meal_plan_output += f"Lunch: {meal_recommendations.get('lunch', 'Not available')}\n"
    meal_plan_output += f"Dinner: {meal_recommendations.get('dinner', 'Not available')}\n"

    return meal_plan_output

def suggest_alternative(food_name, dietary_preference='unknown', top_n=5):
    """
    Finds healthier food alternatives based on cosine similarity and lower calorie/fat content.

    Args:
        food_name (str): The name of the food item to find alternatives for.
        dietary_preference (str, optional): 'Vegetarian', 'Non-Vegetarian', or 'All'. Defaults to 'unknown'.
        top_n (int, optional): The number of healthier alternatives to provide.

    Returns:
        pd.DataFrame: A DataFrame containing the suggested healthier alternatives and their similarity scores,
                      or a message if the food is not found or no healthier alternatives are found.
    """
    # Filter DataFrame based on dietary preference
    if dietary_preference.lower() == 'vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'vegetarian'].copy()
    elif dietary_preference.lower() == 'non-vegetarian':
        filtered_df = df_features[df_features['dietary_preference'] == 'non-vegetarian'].copy()
    else:
        filtered_df = df_features.copy()

    # Find the index of the food item using case-insensitive partial match
    food_indices = filtered_df[filtered_df['name'].str.contains(food_name, case=False, na=False)].index

    if food_indices.empty:
        return pd.DataFrame([{'Recommendation': f"'{food_name}' not found in the dataset for the selected dietary preference."}])

    # Use the first matching index
    food_index = food_indices[0]
    original_food_info = filtered_df.loc[food_index]
    original_calories = original_food_info['calories']
    original_fat = original_food_info['total_fat']

    # Re-calculate similarity for the filtered subset
    if not filtered_df.empty:
        scaler = MinMaxScaler()
        scaled_filtered_features = scaler.fit_transform(filtered_df[selected_features])
        filtered_similarity = cosine_similarity(scaled_filtered_features)

        # Get the similarity scores for the food item using the index in the filtered_df
        filtered_index_in_subset = filtered_df.index.get_loc(food_index)
        scores = list(enumerate(filtered_similarity[filtered_index_in_subset]))

        # Sort the food items based on similarity scores, excluding the item itself
        sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:]

        healthier_alternatives = []
        for i, score in sorted_scores:
            # Get the original index from the filtered_df based on the sorted index
            alternative_index = filtered_df.iloc[i].name
            alternative_food_info = filtered_df.loc[alternative_index]
            alternative_calories = alternative_food_info['calories']
            alternative_fat = alternative_food_info['total_fat']

            # Check if the alternative is healthier (lower calories and total fat)
            if alternative_calories < original_calories and alternative_fat < original_fat:
                healthier_alternatives.append({
                    'Food Name': alternative_food_info['name'],
                    'Calories': alternative_calories,
                    'Protein (g)': alternative_food_info['protein'],
                    'Fat (g)': alternative_food_info['total_fat'],
                    'Similarity Score': round(score, 3)
                })

            # Stop when we have enough recommendations
            if len(healthier_alternatives) >= top_n:
                break

        if healthier_alternatives:
            return pd.DataFrame(healthier_alternatives)
        else:
            return pd.DataFrame([{'Recommendation': f"No healthier alternatives found for '{food_name}' within the selected dietary preference based on lower calories and fat."}])
    else:
        return pd.DataFrame([{'Recommendation': f"No data available for the selected dietary preference."}])

# Test the function
print("Testing suggest_alternative (Beef Steak, Non-Vegetarian):")
display(suggest_alternative('Beef Steak', dietary_preference='Non-Vegetarian', top_n=5))

print("\nTesting suggest_alternative (Apple, Vegetarian):")
display(suggest_alternative('Apple', dietary_preference='Vegetarian', top_n=5))

print("\nTesting suggest_alternative (NonExistentFood, All):")
display(suggest_alternative('NonExistentFood', dietary_preference='All', top_n=5))

import gradio as gr

# Redefine the Gradio interface with new options and inputs
with gr.Blocks(theme=gr.themes.Base()) as interface:
    with gr.Row():
        # Inputs for personalization
        gender_input = gr.Radio(choices=["Male", "Female"], label="Gender")
        age_input = gr.Number(label="Age")

        # Inputs for weight and height with unit options
        with gr.Column():
            gr.Markdown("Weight")
            weight_kg_input = gr.Number(label="Weight (kg)")

        with gr.Column():
            gr.Markdown("Height")
            # This requires handling unit conversion in the backend function
            height_cm_input = gr.Number(label="Height (cm)")
            height_ft_input = gr.Number(label="Height (feet)", visible=False)
            height_in_input = gr.Number(label="Height (inches)", visible=False)
            height_unit_radio = gr.Radio(choices=["cm", "ft/in"], label="Height Unit", value="cm")

    with gr.Row():
        # Update the options radio to include new recommendation types
        option = gr.Radio(
            choices=["Food-based", "Goal-based", "Nutrient-based", "Meal Type", "Meal Plan Generator", "Healthy Substitution"],
            label="Select Recommendation Type",
            value="Food-based"
        )
        dietary_preference_input = gr.Radio(choices=["All", "Vegetarian", "Non-Vegetarian"], label="Select Dietary Preference", value="All")
        top_n_input = gr.Slider(3, 10, step=1, label="Number of Recommendations", value=5)

    with gr.Column() as dynamic_inputs:
        # Existing inputs for Food-based, Goal-based, Nutrient-based, Meal Type
        food_query_input = gr.Textbox(label="Enter Food Name", visible=True)
        goal_input_radio = gr.Radio(choices=["Weight Loss", "Muscle Gain", "Maintenance"], label="Select Goal", visible=False)
        nutrient_input = gr.Dropdown(choices=selected_features, label="Select Nutrient", visible=False)
        with gr.Row(visible=False) as nutrient_range_row:
            min_value_input = gr.Number(label="Minimum Value")
            max_value_input = gr.Number(label="Maximum Value")
        meal_type_input = gr.Radio(choices=['breakfast', 'lunch', 'dinner', 'snack'], label="Select Meal Type", visible=False)

        # New inputs for Meal Plan Generator and Healthy Substitution
        meal_plan_goal_input = gr.Radio(choices=["Weight Loss", "Muscle Gain", "Maintenance"], label="Select Goal for Meal Plan", visible=False)
        substitution_food_input = gr.Textbox(label="Enter Food for Healthy Substitution", visible=False)


    output_dataframe = gr.Dataframe(label="Recommendations", visible=True) # Make DataFrame visible by default for recommendations
    meal_plan_output_text = gr.Textbox(label="Meal Plan", lines=5, visible=False) # Output for Meal Plan, initially hidden
    bmi_bmr_output = gr.Textbox(label="BMI and Daily Needs Information", lines=2)
    recommend_button = gr.Button("Get Recommendations")

    # Update visibility logic to handle new options and inputs
    def update_visibility(selected_option):
        # Hide all dynamic inputs first
        hide_dynamic_inputs = (
            gr.update(visible=False), # food_query_input
            gr.update(visible=False), # goal_input_radio
            gr.update(visible=False), # nutrient_input
            gr.update(visible=False), # nutrient_range_row
            gr.update(visible=False), # meal_type_input
            gr.update(visible=False), # meal_plan_goal_input
            gr.update(visible=False)  # substitution_food_input
        )

        # Control output visibility
        dataframe_visible = gr.update(visible=True)
        meal_plan_text_visible = gr.update(visible=False)


        if selected_option == "Food-based":
            return gr.update(visible=True), *hide_dynamic_inputs[1:], dataframe_visible, meal_plan_text_visible # Show food query, hide others, show dataframe, hide meal plan
        elif selected_option == "Goal-based":
             return hide_dynamic_inputs[0], gr.update(visible=True), *hide_dynamic_inputs[2:], dataframe_visible, meal_plan_text_visible # Show goal radio, hide others, show dataframe, hide meal plan
        elif selected_option == "Nutrient-based":
            return *hide_dynamic_inputs[0:2], gr.update(visible=True), gr.update(visible=True), *hide_dynamic_inputs[4:], dataframe_visible, meal_plan_text_visible # Show nutrient input and range row, hide others, show dataframe, hide meal plan
        elif selected_option == "Meal Type":
            return *hide_dynamic_inputs[0:4], gr.update(visible=True), *hide_dynamic_inputs[5:], dataframe_visible, meal_plan_text_visible # Show meal type radio, hide others, show dataframe, hide meal plan
        elif selected_option == "Meal Plan Generator":
             return *hide_dynamic_inputs[0:5], gr.update(visible=True), hide_dynamic_inputs[6], gr.update(visible=False), gr.update(visible=True) # Show meal plan goal, hide others, hide dataframe, show meal plan output
        elif selected_option == "Healthy Substitution":
             return *hide_dynamic_inputs[0:6], gr.update(visible=True), dataframe_visible, meal_plan_text_visible # Show substitution food input, hide others, show dataframe, hide meal plan
        else: # Default to showing only food query for unknown options
            return gr.update(visible=True), *hide_dynamic_inputs[1:], dataframe_visible, meal_plan_text_visible # Show food query, hide others, show dataframe, hide meal plan


    # Define visibility logic for height units
    def update_height_unit_visibility(selected_unit):
        if selected_unit == "cm":
            return gr.update(visible=True), gr.update(visible=False), gr.update(visible=False)
        elif selected_unit == "ft/in":
            return gr.update(visible=False), gr.update(visible=True), gr.update(visible=True)
        else:
            return gr.update(visible=True), gr.update(visible=False), gr.update(visible=False) # Default to cm

    option.change(
        update_visibility,
        inputs=[option],
        outputs=[
            food_query_input, goal_input_radio, nutrient_input, nutrient_range_row, meal_type_input,
            meal_plan_goal_input, substitution_food_input,
            output_dataframe, meal_plan_output_text # Include output components in visibility update
        ]
    )

    height_unit_radio.change(
        update_height_unit_visibility,
        inputs=[height_unit_radio],
        outputs=[height_cm_input, height_ft_input, height_in_input]
    )

    # The button click logic will be updated in the next step to handle new options
    # recommend_button.click(...)

# The interface will be launched in a later step after updating the recommend function
# interface.launch()

# Update the main recommend function to handle new recommendation types
def recommend(option, food_query, goal_query, nutrient, min_value, max_value, meal_type, dietary_preference, top_n, gender, age, weight_kg, height_cm, height_ft, height_in, height_unit, meal_plan_goal, substitution_food):
    print(f"Selected Option: {option}") # Debugging print
    print(f"Dietary Preference: {dietary_preference}") # Debugging print
    print(f"Top N: {top_n}") # Debugging print

    # Handle height unit conversion
    height = None
    if height_unit == "cm" and height_cm is not None:
        height = height_cm
        print(f"Height (cm): {height_cm}") # Debugging print
    elif height_unit == "ft/in" and height_ft is not None and height_in is not None:
        # Convert feet and inches to cm
        height = (height_ft * 30.48) + (height_in * 2.54)
        print(f"Height (ft): {height_ft}, Height (in): {height_in}") # Debugging print


    # Calculate BMI and BMR
    bmi, bmr = calculate_bmi_bmr(gender, age, weight_kg, height)
    print(f"BMI: {bmi}, BMR: {bmr}") # Debugging print


    bmi_bmr_info = ""
    daily_needs = None
    if bmi is not None and bmr is not None:
        bmi_bmr_info = f"BMI: {bmi:.2f}, BMR: {bmr:.2f}"
        # Check if all required inputs are provided for daily needs calculation
        if gender and age and weight_kg and height:
            daily_needs = estimate_daily_needs(bmr)
            if daily_needs:
                 bmi_bmr_info += f", TDEE: {daily_needs['tdee']:.2f}, Protein: {daily_needs['protein_grams']:.2f}g, Carbs: {daily_needs['carbs_grams']:.2f}g, Fat: {daily_needs['fat_grams']:.2f}g"
        else:
             bmi_bmr_info += "\nProvide all personal details to estimate daily needs."
    else:
         bmi_bmr_info = "Could not calculate BMI or BMR. Please check your inputs."


    # Initialize outputs (DataFrame for recommendations, Textbox for meal plan)
    recommendations_df_output = pd.DataFrame([{'Recommendation': 'Select a recommendation type and enter details.'}])
    meal_plan_text_output = ""

    # Call the appropriate recommendation function based on the selected option
    try:
        if option == "Food-based":
            print(f"Food Query: {food_query}") # Debugging print
            recommendations_df_output = recommend_food(food_query, dietary_preference=dietary_preference, top_n=top_n, daily_needs=daily_needs)
            # Clear the meal plan output when displaying dataframe recommendations
            meal_plan_text_output = ""
        elif option == "Goal-based":
            print(f"Goal Query: {goal_query}") # Debugging print
            recommendations_df_output = goal_based_recommendation(goal_query, dietary_preference=dietary_preference, top_n=top_n, daily_needs=daily_needs)
            # Clear the meal plan output when displaying dataframe recommendations
            meal_plan_text_output = ""
        elif option == "Nutrient-based":
            print(f"Nutrient: {nutrient}, Min Value: {min_value}, Max Value: {max_value}") # Debugging print
            if nutrient is None:
                 recommendations_df_output = pd.DataFrame([{'Recommendation': "Please specify a nutrient for Nutrient-based recommendation."}])
            else:
                recommendations_df_output = nutrient_based_recommendation(nutrient=nutrient, min_value=min_value, max_value=max_value, dietary_preference=dietary_preference, top_n=top_n, daily_needs=daily_needs)
            # Clear the meal plan output when displaying dataframe recommendations
            meal_plan_text_output = ""
        elif option == "Meal Type":
            print(f"Meal Type: {meal_type}") # Debugging print
            if meal_type is None:
                 recommendations_df_output = pd.DataFrame([{'Recommendation': "Please specify a meal type for Meal Type recommendation."}])
            else:
                recommendations_df_output = meal_type_recommendation(meal_type=meal_type, dietary_preference=dietary_preference, top_n=top_n, daily_needs=daily_needs)
            # Clear the meal plan output when displaying dataframe recommendations
            meal_plan_text_output = ""
        elif option == "Meal Plan Generator":
            print(f"Meal Plan Goal: {meal_plan_goal}") # Debugging print
            if meal_plan_goal is None:
                 meal_plan_text_output = "Please select a goal for the meal plan."
                 recommendations_df_output = pd.DataFrame() # Empty dataframe when showing meal plan
            else:
                # Call the generate_meal_plan function
                meal_plan_text_output = generate_meal_plan(meal_plan_goal, dietary_preference=dietary_preference, daily_needs=daily_needs)
                recommendations_df_output = pd.DataFrame() # Empty dataframe when showing meal plan
        elif option == "Healthy Substitution":
            print(f"Substitution Food: {substitution_food}") # Debugging print
            if substitution_food is None or substitution_food.strip() == "":
                recommendations_df_output = pd.DataFrame([{'Recommendation': "Please enter a food name for healthy substitution."}])
            else:
                # Call the suggest_alternative function
                recommendations_df_output = suggest_alternative(substitution_food, dietary_preference=dietary_preference, top_n=top_n)
            # Clear the meal plan output when displaying dataframe recommendations
            meal_plan_text_output = ""
        else:
            recommendations_df_output = pd.DataFrame([{'Recommendation': "Invalid recommendation option selected."}])
            # Clear the meal plan output for invalid options
            meal_plan_text_output = ""
    except Exception as e:
        print(f"An error occurred during recommendation: {e}") # Debugging print
        recommendations_df_output = pd.DataFrame([{'Recommendation': f"An error occurred: {e}"}])
        meal_plan_text_output = ""


    # Ensure the output components match the return values
    return recommendations_df_output, bmi_bmr_info, meal_plan_text_output


# Link button click to the updated recommendation function
with interface:
    recommend_button.click(
        recommend,
        inputs=[
            option, food_query_input, goal_input_radio, nutrient_input, min_value_input, max_value_input,
            meal_type_input, dietary_preference_input, top_n_input, gender_input, age_input, weight_kg_input,
            height_cm_input, height_ft_input, height_in_input, height_unit_radio,
            meal_plan_goal_input, substitution_food_input
        ],
        outputs=[output_dataframe, bmi_bmr_output, meal_plan_output_text] # Link outputs to both components
    )

# Launch the interface
# interface.launch() # Keep commented out as it's already running
