import os
import random
import pandas as pd

# Define vocabulary components for rich programmatic synthesis
HINDI_PRONOUNS = ["main", "mai", "mujhe", "mera", "meri", "hum", "humein", "humara", "mere"]
HINDI_VERBS_BE = ["hoon", "hu", "hai", "hain", "tha", "thi", "the", "ho"]
HINDI_NEGATIONS = ["nahi", "nhi", "na", "mat"]

# Normal templates (0)
NORMAL_TEMPLATES = [
    "aaj {friend_syn} ke sath {activity_syn} gaya, bohot {enjoy_syn} kiya.",
    "kya mast {media_syn} dekhi kal yaar, script aur acting dono top level thi.",
    "finally coding contest me rank {rank_syn} aayi! super excited for the next round.",
    "mom ne aaj {food_syn} banaya hai, pure ghar me mast khushboo aa rahi hai.",
    "new job ka update: first week was amazing! team is very helpful and work-life balance is great.",
    "aaj weather bohot {weather_syn} hai, shaam ko chai aur {food_syn2} ke sath enjoy karenge.",
    "college ki offline classes start ho gayi hain, purane dosto se milkar accha laga.",
    "just finished reading {book_syn}, highly recommend to anyone interested in productivity.",
    "gym join kiya aaj se, fitness goals set karne ka time aa gaya hai.",
    "weekend ka scene toh sorted hai, dosto ke sath gaming tournament khelna hai.",
    "kya aap logo ne naya song suna? beat bohot catch aur soothing hai.",
    "morning walk par gaya tha aaj, fresh air aur peace of mind dono mil gaye.",
    "aaj pure din coding ki aur successfully bug fix kar diya, relief feel ho raha hai.",
    "diwali ke liye shopping start ho gayi, markets full decorated hain.",
    "apne pet dog ke sath time spend kiya aaj, unki excitement dekhkar stress gayab ho jata hai."
]

# Mild Distress templates (1)
MILD_DISTRESS_TEMPLATES = [
    "office ka workload bohot {stress_syn} ho raha hai, samajh nahi aa raha kaise manage karu.",
    "exam paas aa rahe hain aur syllabus cover nahi hua, anxiety feel ho rahi hai thodi.",
    "sleep cycle bilkul bigad chuka hai. subah ke {time_syn} baje tak nind nahi aati.",
    "din bhar tiredness rehti hai, energy levels bilkul zero feel ho rahe hain aajkal.",
    "kabhi kabhi lagta hai main sahi track par hu ya nahi, career ko lekar thoda confused hu.",
    "ghar walo se thoda heated argument ho gaya, mood pura off ho gaya hai.",
    "life thodi boring aur repetitive ho gayi hai, kuch naya karne ka motivation nahi mil raha.",
    "health thodi kharab chal rahi hai, sir me continuous dard rehta hai screen time ki wajah se.",
    "social media dekh kar thoda low feel hota hai, sabki life perfect lagti hai except mine.",
    "work-life balance distrupt ho gaya hai, personal life ke liye bilkul time nahi mil raha.",
    "akela feel ho raha hai aajkal, lagta hai dosto ke sath gap badh gaya hai.",
    "ek small mistake ki wajah se project submit nahi kar paya timely, tension ho rahi hai.",
    "weather itna dull hai aaj aur mind me bas negative thoughts hi chal rahe hain.",
    "money constraints ki wajah se thoda stress chal raha hai, budget manage karna tough ho raha.",
    "pata nahi kyu par bina baat ke ghabrahat ho rahi hai chest me, feeling anxious."
]

# Severe Distress templates (2)
SEVERE_DISTRESS_TEMPLATES = [
    "sab khatam ho gaya. main ab aur bardasht nahi kar sakta. I want to end everything.",
    "har roz lagta hai mar jau toh behtar hoga. main sabke liye ek bojh ban chuka hu.",
    "depressed feel ho raha hai bohot zyada. subah uthne ka mann nahi karta, bas andhere me leta rehta hu.",
    "rona nahi ruk raha aaj. I feel completely empty and hollow inside, please help me.",
    "my mind is killing me. aisi anxiety hoti hai ki saans lena mushkil ho jata hai, extreme panic.",
    "is duniya me mera koi nahi hai. completely isolated aur abandoned feel kar raha hu, dead inside.",
    "pichle {months_syn} mahino se depression se lad raha hu, ab saari umeed khatam ho gayi hai.",
    "worthless aur useless feel hota hai har second. mere hone ya na hone se kisi ko farq nahi padta.",
    "self-harm karne ke thoughts aa rahe hain baar baar, control karna bohot mushkil ho raha hai.",
    "insomnia extreme par hai, 3 din se nahi soya. dimaag fatne ko hai aur lagta hai main pagal ho jaunga.",
    "mere seene me lagatar dard hai aur main bilkul hopeless ho chuka hu, life feels like a prison.",
    "saari khushiyan khatam ho gayi hain, life ka koi purpose nahi dikh raha. sab kuch chodh dene ka mann hai.",
    "please call a helpline or someone, main suicide ke baare me soch raha hu, cannot fight this pain anymore.",
    "no matter kitni koshish karu, sab bigad jata hai. andhar se bilkul tut chuka hu, no hope left.",
    "aaj fir se panic attack aaya, haath paanv kaanp rahe the, i thought main mar jaunga."
]

# Fillers for synthesis to increase samples count and variety
FRIEND_WORDS = ["dosto", "friends", "bhai", "yaar", "roommate", "colleagues"]
ACTIVITY_WORDS = ["cricket khelne", "movie dekhne", "dinner karne", "shopping karne", "ghumne", "tea corner"]
ENJOY_WORDS = ["enjoy", "maza", "fun", "timepass"]
MEDIA_WORDS = ["movie", "web series", "netflix series", "documentary", "anime"]
RANK_WORDS = ["under 100", "top 5", "1", "10", "achhi"]
FOOD_WORDS = ["paneer tikka", "biryani", "momos", "chole bhature", "pizza", "home-cooked food"]
FOOD_WORDS2 = ["pakode", "samosa", "garam chai", "cookies"]
WEATHER_WORDS = ["suhana", "mast", "awesome", "pleasant", "cool"]
BOOK_WORDS = ["Atomic Habits", "Psychology of Money", "a self-help book", "a sci-fi novel"]

STRESS_WORDS = ["zyada", "heavy", "intense", "overwhelming", "toxic"]
TIME_WORDS = ["3", "4", "5", "early morning"]

MONTHS_WORDS = ["6", "3", "12", "kai"]

def generate_sample(label):
    if label == 0:
        template = random.choice(NORMAL_TEMPLATES)
        text = template.format(
            friend_syn=random.choice(FRIEND_WORDS),
            activity_syn=random.choice(ACTIVITY_WORDS),
            enjoy_syn=random.choice(ENJOY_WORDS),
            media_syn=random.choice(MEDIA_WORDS),
            rank_syn=random.choice(RANK_WORDS),
            food_syn=random.choice(FOOD_WORDS),
            food_syn2=random.choice(FOOD_WORDS2),
            weather_syn=random.choice(WEATHER_WORDS),
            book_syn=random.choice(BOOK_WORDS)
        )
    elif label == 1:
        template = random.choice(MILD_DISTRESS_TEMPLATES)
        text = template.format(
            stress_syn=random.choice(STRESS_WORDS),
            time_syn=random.choice(TIME_WORDS)
        )
    else:
        template = random.choice(SEVERE_DISTRESS_TEMPLATES)
        text = template.format(
            months_syn=random.choice(MONTHS_WORDS)
        )
    
    # Introduce spelling variants randomly
    words = text.split()
    for i, w in enumerate(words):
        wl = w.lower()
        if wl in ["bohot", "bahut"]:
            words[i] = random.choice(["bohot", "bahut", "boht", "bhaut"])
        elif wl in ["raha", "rha"]:
            words[i] = random.choice(["raha", "rha", "rahe", "rhe"])
        elif wl in ["nhi", "nahi"]:
            words[i] = random.choice(["nahi", "nhi", "nahii", "ni"])
        elif wl in ["accha", "acha", "achha"]:
            words[i] = random.choice(["accha", "acha", "achha", "ache"])
        elif wl in ["dost", "dosto"]:
            words[i] = random.choice(["dost", "dosto", "friends", "yaar"])
        elif wl in ["feel", "feeling"]:
            words[i] = random.choice(["feel", "feeling", "feelings"])
    
    return " ".join(words)

def main():
    print("Generating synthetic Hinglish mental health dataset...")
    
    data = []
    
    # Generate 300 samples for each class -> 900 total samples
    # We will generate a mix of programmatic variations and predefined hand-crafted phrases to ensure premium quality.
    for label in [0, 1, 2]:
        samples_set = set()
        attempts = 0
        while len(samples_set) < 300 and attempts < 2000:
            sample = generate_sample(label)
            samples_set.add(sample)
            attempts += 1
            
        for s in samples_set:
            data.append({"text": s, "label": label})
            
    df = pd.DataFrame(data)
    
    # Shuffle the dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Ensure folder exists
    os.makedirs("data", exist_ok=True)
    
    output_path = os.path.join("data", "mental_health_hinglish.csv")
    df.to_csv(output_path, index=False)
    
    print(f"Dataset successfully created at {output_path}!")
    print(f"Total samples: {len(df)}")
    print(df['label'].value_counts())
    
    print("\n--- SAMPLE DATA ---")
    for idx, row in df.head(10).iterrows():
        print(f"Label {row['label']}: {row['text']}")

if __name__ == "__main__":
    main()
