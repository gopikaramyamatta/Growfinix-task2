"""
TOUR ENQUIRY CONVERSION PREDICTION
Complete self-contained implementation
Run this file directly - no external data needed!
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, 
                             classification_report)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("TOUR ENQUIRY CONVERSION PREDICTION MODEL")
print("="*60)

# =============================================
# STEP 1: GENERATE SYNTHETIC DATA
# =============================================

print("\n📊 Generating synthetic tour enquiry data...")

np.random.seed(42)
n_samples = 2000

# Generate text enquiries with conversion signals
def generate_text(will_convert):
    if will_convert:
        texts = [
            "I want to book the city tour for 4 people next Friday",
            "Please reserve 2 tickets for the food tasting tour",
            "We're ready to book the adventure tour for our group of 6",
            "Can you confirm availability for the cultural tour next week?",
            "I'd like to book the historical tour for my family of 5",
            "Ready to book! Please send payment details for 3 people",
            "We want to book the nature tour for this weekend"
        ]
    else:
        texts = [
            "Hi, how much does the city tour cost?",
            "Just browsing, what tours do you offer?",
            "Is the food tour available in summer?",
            "Do you have any recommendations?",
            "What's included in the tour package?",
            "I'm just researching options for my trip",
            "Can you send me more information?"
        ]
    return np.random.choice(texts)

# Generate dataset
data = pd.DataFrame({
    'enquiry_text': [generate_text(np.random.random() < 0.25) for _ in range(n_samples)],
    'submission_hour': np.random.randint(6, 23, n_samples),
    'day_of_week': np.random.choice(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'], n_samples),
    'age_group': np.random.choice(['18-25','26-35','36-45','46-55','55+'], n_samples),
    'country': np.random.choice(['USA','UK','Canada','Australia','Germany','France','Other'], n_samples),
    'device': np.random.choice(['Mobile','Desktop','Tablet'], n_samples)
})

# Create target with realistic conversion pattern
data['converted'] = 0
for idx in range(n_samples):
    prob = 0.20  # base conversion rate
    
    # Text signals
    text = data.loc[idx, 'enquiry_text'].lower()
    if 'book' in text or 'reserve' in text or 'confirm' in text:
        prob += 0.30
    if '?' in text:
        prob -= 0.10
    if len(text) > 50:
        prob += 0.10
        
    # Time signals
    if data.loc[idx, 'submission_hour'] >= 18 or data.loc[idx, 'submission_hour'] <= 9:
        prob += 0.10
    if data.loc[idx, 'day_of_week'] in ['Sat', 'Sun']:
        prob += 0.10
        
    # Demographic signals
    if data.loc[idx, 'age_group'] in ['26-35', '36-45']:
        prob += 0.10
    if data.loc[idx, 'country'] in ['USA', 'UK']:
        prob += 0.10
        
    prob = min(1, max(0, prob + np.random.normal(0, 0.05)))
    data.loc[idx, 'converted'] = 1 if np.random.random() < prob else 0

print(f"✅ Generated {len(data)} enquiries")
print(f"   Conversion rate: {data['converted'].mean():.1%}")
print(f"   Converted: {data['converted'].sum()}")
print(f"   Not converted: {len(data) - data['converted'].sum()}")

# =============================================
# STEP 2: FEATURE ENGINEERING
# =============================================

print("\n🔧 Engineering features...")

# Text features
data['text_length'] = data['enquiry_text'].str.len()
data['word_count'] = data['enquiry_text'].str.split().str.len()
data['has_question'] = data['enquiry_text'].str.contains('\?').astype(int)
data['has_booking_word'] = data['enquiry_text'].str.lower().str.contains('book|reserve|confirm|payment').astype(int)
data['has_price_word'] = data['enquiry_text'].str.lower().str.contains('price|cost|how much').astype(int)

# Time features
data['is_weekend'] = data['day_of_week'].isin(['Sat','Sun']).astype(int)
data['is_evening'] = ((data['submission_hour'] >= 18) | (data['submission_hour'] <= 9)).astype(int)

# Prepare features
feature_cols = ['text_length', 'word_count', 'has_question', 'has_booking_word', 
                'has_price_word', 'submission_hour', 'is_weekend', 'is_evening',
                'age_group', 'country', 'device']

X = data[feature_cols]
y = data['converted']

print(f"✅ Created {len(feature_cols)} features")

# =============================================
# STEP 3: TRAIN-TEST SPLIT
# =============================================

print("\n📂 Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"   Training: {len(X_train)} samples")
print(f"   Test: {len(X_test)} samples")
print(f"   Training conversion rate: {y_train.mean():.1%}")
print(f"   Test conversion rate: {y_test.mean():.1%}")

# =============================================
# STEP 4: BUILD MODELS
# =============================================

print("\n🤖 Building and training models...")

# Preprocessing pipeline
categorical_cols = ['age_group', 'country', 'device']
numeric_cols = ['text_length', 'word_count', 'has_question', 'has_booking_word',
                'has_price_word', 'submission_hour', 'is_weekend', 'is_evening']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_cols),
    ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_cols)
])

# Model 1: Logistic Regression (No SMOTE)
model1 = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(random_state=42, max_iter=1000))
])

# Model 2: Logistic Regression with SMOTE
model2 = ImbPipeline([
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42, sampling_strategy=0.5)),
    ('classifier', LogisticRegression(random_state=42, max_iter=1000))
])

# Model 3: Random Forest (No SMOTE)
model3 = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# Model 4: Random Forest with SMOTE
model4 = ImbPipeline([
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42, sampling_strategy=0.5)),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

models = {
    'Logistic Regression': model1,
    'Logistic Regression + SMOTE': model2,
    'Random Forest': model3,
    'Random Forest + SMOTE': model4
}

# =============================================
# STEP 5: TRAIN AND EVALUATE
# =============================================

print("\n" + "="*60)
print("MODEL PERFORMANCE RESULTS")
print("="*60)

results = {}

for name, model in models.items():
    print(f"\n📊 {name}")
    print("-"*40)
    
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    
    results[name] = {
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1 Score': f1,
        'ROC AUC': roc
    }
    
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  ROC AUC:   {roc:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n  Confusion Matrix:")
    print(f"    TN: {cm[0,0]:4d}  FP: {cm[0,1]:4d}")
    print(f"    FN: {cm[1,0]:4d}  TP: {cm[1,1]:4d}")

# =============================================
# STEP 6: RESULTS COMPARISON
# =============================================

print("\n" + "="*60)
print("MODEL COMPARISON SUMMARY")
print("="*60)

results_df = pd.DataFrame(results).T.round(4)
print("\n", results_df)

# Find best model
best_model_name = results_df['F1 Score'].idxmax()
best_f1 = results_df.loc[best_model_name, 'F1 Score']

print(f"\n🏆 BEST MODEL: {best_model_name}")
print(f"   F1 Score: {best_f1:.4f}")

# =============================================
# STEP 7: FEATURE IMPORTANCE (Random Forest)
# =============================================

print("\n" + "="*60)
print("FEATURE IMPORTANCE (Random Forest + SMOTE)")
print("="*60)

# Get feature importance from Random Forest with SMOTE
rf_model = model4.named_steps['classifier']
preprocessor.fit(X_train)

# Get feature names
feature_names = numeric_cols.copy()
for cat in categorical_cols:
    categories = X_train[cat].unique()
    for cat_val in categories[1:]:  # drop first
        feature_names.append(f"{cat}_{cat_val}")

importances = rf_model.feature_importances_
feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values('Importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))

# =============================================
# STEP 8: BUSINESS INSIGHTS
# =============================================

print("\n" + "="*60)
print("BUSINESS INSIGHTS & RECOMMENDATIONS")
print("="*60)

print("\n🔑 KEY FINDINGS:")
print("   • Booking intent words (book, reserve) strongly predict conversion")
print("   • Weekend and evening enquiries have higher conversion rates")
print("   • Longer enquiries with more detail tend to convert better")
print("   • Questions in enquiries often indicate lower intent")

print("\n💡 RECOMMENDATIONS:")
print("   • Prioritize leads with booking intent words for immediate follow-up")
print("   • Respond faster to weekend/evening enquiries")
print("   • Use the model to score leads and focus sales efforts")
print("   • Retrain model monthly with new conversion data")

print("\n🚀 NEXT STEPS:")
print("   1. Save the best model: joblib.dump(model, 'conversion_model.pkl')")
print("   2. Deploy as API for real-time lead scoring")
print("   3. Integrate with CRM to automate lead prioritization")
print("   4. Monitor model performance and update regularly")

print("\n" + "="*60)
print("✅ ANALYSIS COMPLETE!")
print("="*60)

# =============================================
# OPTIONAL: SAVE MODEL
# =============================================

# Uncomment to save the best model
# import joblib
# joblib.dump(model4, 'tour_conversion_model.pkl')
# print("\n💾 Model saved as 'tour_conversion_model.pkl'")