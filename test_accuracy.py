#!/usr/bin/env python3
"""
Test script to evaluate baby name classifier accuracy on 1000 names.
Uses popular baby names with known genders.
"""
import requests
import json
from collections import Counter

# Backend API URL
API_URL = "http://localhost:8000"

# Popular baby names dataset (500 boys + 500 girls = 1000 names)
# These are real popular names from SSA data
GIRLS_NAMES = [
    "Emma", "Olivia", "Ava", "Isabella", "Sophia", "Mia", "Charlotte", "Amelia", "Harper", "Evelyn",
    "Abigail", "Emily", "Elizabeth", "Mila", "Ella", "Avery", "Sofia", "Camila", "Aria", "Scarlett",
    "Victoria", "Madison", "Luna", "Grace", "Chloe", "Penelope", "Layla", "Riley", "Zoey", "Nora",
    "Lily", "Eleanor", "Hannah", "Lillian", "Addison", "Aubrey", "Ellie", "Stella", "Natalie", "Zoe",
    "Leah", "Hazel", "Violet", "Aurora", "Savannah", "Audrey", "Brooklyn", "Bella", "Claire", "Skylar",
    "Lucy", "Paisley", "Everly", "Anna", "Caroline", "Nova", "Genesis", "Emilia", "Kennedy", "Samantha",
    "Maya", "Willow", "Kinsley", "Naomi", "Aaliyah", "Elena", "Sarah", "Ariana", "Allison", "Gabriella",
    "Alice", "Madelyn", "Cora", "Ruby", "Eva", "Serenity", "Autumn", "Adeline", "Hailey", "Gianna",
    "Valentina", "Isla", "Eliana", "Quinn", "Nevaeh", "Ivy", "Sadie", "Piper", "Lydia", "Alexa",
    "Josephine", "Emery", "Julia", "Delilah", "Arianna", "Vivian", "Kaylee", "Sophie", "Brielle", "Madeline",
    "Peyton", "Rylee", "Clara", "Hadley", "Melanie", "Mackenzie", "Reagan", "Adalynn", "Liliana", "Aubree",
    "Jade", "Katherine", "Isabelle", "Natalia", "Raelynn", "Maria", "Athena", "Ximena", "Arya", "Leilani",
    "Taylor", "Faith", "Rose", "Kylie", "Alexandra", "Mary", "Margaret", "Lyla", "Ashley", "Amaya",
    "Eliza", "Brianna", "Bailey", "Andrea", "Khloe", "Jasmine", "Melody", "Iris", "Isabel", "Norah",
    "Annabelle", "Valeria", "Emerson", "Adalyn", "Ryleigh", "Eden", "Emersyn", "Anastasia", "Kayla", "Alyssa",
    "Juliana", "Charlie", "Esther", "Ariel", "Cecilia", "Valerie", "Alina", "Molly", "Reese", "Aliyah",
    "Lilly", "Parker", "Finley", "Morgan", "Sydney", "Jordyn", "Eloise", "Trinity", "Daisy", "Kimberly",
    "Lauren", "Genevieve", "Sara", "Arabella", "Harmony", "Elise", "Remi", "Teagan", "Alexis", "London",
    "Sloane", "Laila", "Lucia", "Diana", "Juliette", "Sienna", "Elliana", "Londyn", "Ayla", "Callie",
    "Gracie", "Josie", "Amara", "Jocelyn", "Daniela", "Everleigh", "Mya", "Rachel", "Summer", "Alana",
    "Brooke", "Alaina", "Mckenzie", "Catherine", "Amy", "Presley", "Journee", "Rosalie", "Ember", "Brynlee",
    "Rowan", "Joanna", "Paige", "Rebecca", "Ana", "Sawyer", "Mariah", "Nicole", "Brooklynn", "Payton",
    "Marley", "Fiona", "Georgia", "Lila", "Harley", "Adelyn", "Alivia", "Noelle", "Gemma", "Vanessa",
    "Journey", "Makayla", "Angelina", "Justice", "Adriana", "Jenna", "Sawyer", "Mckenna", "Mariana", "Kali",
    "Tessa", "Sydney", "Phoebe", "Catalina", "Maggie", "Julianna", "Oakley", "Kailani", "Kendra", "Kylee",
    "Hope", "Aliyah", "Maci", "Kali", "Aspen", "Mallory", "Angela", "Melissa", "Dakota", "Rylie",
    "Nina", "Sage", "Gabriela", "Ophelia", "Veronica", "Celeste", "Cassidy", "Nyla", "Lennon", "Camilla",
    "Reign", "Juniper", "Brynn", "Sienna", "Destiny", "Myla", "Lola", "Amina", "Vivienne", "Amy",
    "Hallie", "Camille", "Zara", "Mabel", "Miriam", "Evangeline", "Kaia", "Rosemary", "Gabrielle", "Lucille",
    "Abby", "Poppy", "Valery", "Leila", "Talia", "Viviana", "Nylah", "Nora", "Malia", "Sarai",
    "Adaline", "Alayna", "Leia", "Elaina", "Anne", "Harmony", "Sutton", "Kyleigh", "Lyric", "Daniella",
    "Vivian", "Rylan", "Elianna", "Madeleine", "Lena", "Addilyn", "Selena", "Maisie", "Michelle", "Kendra",
    "Tatum", "Haven", "Charlee", "Braelynn", "Maddison", "Stephanie", "Ruth", "Bianca", "Emely", "Annalise",
    "Bethany", "Kaylani", "Millie", "Beatrice", "Gia", "Ellianna", "Madilyn", "Esmeralda", "Kaia", "Palmer",
    "Kinley", "Thea", "Maggie", "April", "Kennedi", "Gracelyn", "Noa", "Charley", "Lainey", "Madelynn",
    "Leighton", "Tiffany", "Blair", "Adelynn", "Marlee", "Cali", "Shelby", "Hanna", "Serena", "Keira",
    "Jaliyah", "Erin", "Phoenix", "Katelyn", "Lana", "Saylor", "Hayden", "Raelyn", "Aileen", "Skye",
    "Charleigh", "Aniyah", "Luciana", "Nadia", "Meredith", "Laura", "Frances", "Jolie", "Adelina", "Natasha",
    "Stevie", "Brittany", "Rayna", "Kalani", "Emelia", "Felicity", "Ainsley", "Miracle", "Hattie", "Gracelyn",
    "Evelynn", "Freya", "Alani", "Heidi", "Gwendolyn", "Vera", "Kira", "Zahra", "Alexandria", "Alanna",
    "Mara", "Liana", "Collins", "Maia", "Cameron", "Rosie", "Edith", "Lexi", "Alessandra", "Addyson",
    "Keira", "Kamila", "Jane", "Celine", "Anaya", "Daniella", "Barbara", "Helen", "Haisley", "Blakely",
    "Arielle", "Aylin", "Christina", "Willa", "Chelsea", "Megan", "Gracelynn", "Lara", "Marilyn", "Reyna",
    "Zariah", "Elle", "Zariyah", "Estrella", "Legacy", "Alaia", "Stevie", "Mira", "Amiyah", "Joyce",
    "Janelle", "Paris", "Mikayla", "Lorelei", "Pearl", "Maliyah", "Giovanna", "Malia", "Mylah", "Jamie",
    "Yaretzi", "Danna", "Allie", "Logan", "Lilith", "Macy", "Bridget", "Mara", "Halle", "Brinley",
    "Kate", "Elisa", "Charli", "Priscilla", "Elliott", "Wren", "Alondra", "Carmen", "Ezra", "Liv",
    "Amari", "Kelsey", "Savanna", "Nayeli", "Penny", "Alaya", "Jolene", "Kensley", "Elsie", "Lennox"
]

BOYS_NAMES = [
    "Liam", "Noah", "Oliver", "Elijah", "William", "James", "Benjamin", "Lucas", "Henry", "Alexander",
    "Mason", "Michael", "Ethan", "Daniel", "Jacob", "Logan", "Jackson", "Levi", "Sebastian", "Mateo",
    "Jack", "Owen", "Theodore", "Aiden", "Samuel", "Joseph", "John", "David", "Wyatt", "Matthew",
    "Luke", "Asher", "Carter", "Julian", "Grayson", "Leo", "Jayden", "Gabriel", "Isaac", "Lincoln",
    "Anthony", "Hudson", "Dylan", "Ezra", "Thomas", "Charles", "Christopher", "Jaxon", "Maverick", "Josiah",
    "Isaiah", "Andrew", "Elias", "Joshua", "Nathan", "Caleb", "Ryan", "Adrian", "Miles", "Eli",
    "Nolan", "Christian", "Aaron", "Cameron", "Ezekiel", "Colton", "Luca", "Landon", "Hunter", "Jonathan",
    "Santiago", "Axel", "Easton", "Cooper", "Jeremiah", "Angel", "Roman", "Connor", "Jameson", "Robert",
    "Greyson", "Jordan", "Ian", "Carson", "Jaxson", "Leonardo", "Nicholas", "Dominic", "Austin", "Everett",
    "Brooks", "Xavier", "Kai", "Jose", "Parker", "Adam", "Jace", "Wesley", "Kayden", "Silas",
    "Bennett", "Declan", "Waylon", "Weston", "Evan", "Emmett", "Micah", "Ryder", "Beau", "Damian",
    "Brayden", "Gael", "Rowan", "Harrison", "Bryson", "Sawyer", "Amir", "Kingston", "Jason", "Giovanni",
    "Vincent", "Ayden", "Chase", "Myles", "Diego", "Nathaniel", "Legend", "Jonah", "River", "Tyler",
    "Cole", "Braxton", "George", "Milo", "Zachary", "Ashton", "Luis", "Jasper", "Kaiden", "Adriel",
    "Gavin", "Bentley", "Calvin", "Zion", "Juan", "Maxwell", "Max", "Ryker", "Carlos", "Emmanuel",
    "Jayce", "Lorenzo", "Ivan", "Jude", "August", "Kevin", "Malachi", "Elliott", "Rhett", "Archer",
    "Karter", "Arthur", "Luka", "Elliot", "Thiago", "Brandon", "Camden", "Justin", "Jesus", "Maddox",
    "King", "Theo", "Enzo", "Matteo", "Emiliano", "Dean", "Hayden", "Finn", "Brody", "Antonio",
    "Abel", "Alex", "Tristan", "Graham", "Zayden", "Judah", "Xander", "Miguel", "Atlas", "Messiah",
    "Barrett", "Tucker", "Timothy", "Alan", "Edward", "Leon", "Dawson", "Eric", "Ace", "Victor",
    "Abraham", "Nicolas", "Jesse", "Charlie", "Patrick", "Walker", "Joel", "Richard", "Beckett", "Blake",
    "Alejandro", "Avery", "Grant", "Peter", "Oscar", "Matias", "Amari", "Lukas", "Andres", "Arlo",
    "Colt", "Adonis", "Kyrie", "Steven", "Felix", "Preston", "Marcus", "Holden", "Emilio", "Remington",
    "Jeremy", "Kaleb", "Brantley", "Bryce", "Mark", "Knox", "Israel", "Phoenix", "Kobe", "Nash",
    "Griffin", "Caden", "Kenneth", "Kyler", "Hayes", "Jax", "Rafael", "Beckham", "Javier", "Maximus",
    "Simon", "Paul", "Omar", "Kaden", "Kash", "Lane", "Bryan", "Riley", "Zane", "Louis",
    "Aidan", "Paxton", "Maximiliano", "Karson", "Cash", "Cayden", "Emerson", "Tobias", "Ronan", "Brian",
    "Dallas", "Bradley", "Jorge", "Walter", "Josue", "Khalil", "Damien", "Jett", "Kairo", "Zander",
    "Andre", "Cohen", "Crew", "Hendrix", "Colin", "Chance", "Malakai", "Clayton", "Daxton", "Malcolm",
    "Lennox", "Martin", "Jaden", "Kayson", "Bodhi", "Francisco", "Cody", "Erick", "Kameron", "Atticus",
    "Dante", "Jensen", "Cruz", "Finley", "Brady", "Joaquin", "Anderson", "Gunner", "Muhammad", "Zayne",
    "Derek", "Raymond", "Kyle", "Reid", "Orion", "Sergio", "Tate", "Cesar", "Gage", "Corbin",
    "Iker", "Mario", "Wade", "Ari", "Hector", "Jasiah", "Omari", "Jaiden", "Seth", "Nehemiah",
    "Otto", "Dalton", "Oakley", "Zayn", "Cade", "Rodrigo", "Ellis", "Tyson", "Donovan", "Conor",
    "Guillermo", "Izaiah", "Corey", "Kyson", "Shane", "Royce", "Lawson", "Noel", "Eduardo", "Romeo",
    "Ismael", "Marshall", "Solomon", "Kolton", "Cyrus", "Desmond", "Simon", "Alonzo", "Manuel", "Rory",
    "Fabian", "Alexis", "Kellen", "Trenton", "Kade", "Armando", "Trey", "Leonel", "Ruben", "Adan",
    "Mathias", "Grady", "Saul", "Rocco", "Sullivan", "Allen", "Dakota", "Keegan", "Morgan", "Ryland",
    "Garrett", "Elliot", "Asa", "Kamden", "Douglas", "Julius", "Romeo", "Ares", "Zeke", "Adriel",
    "Apollo", "Landen", "Sullivan", "Jared", "Keith", "Pierce", "Uriel", "Devin", "Kyng", "Titus",
    "Alijah", "Stefan", "Tripp", "Princeton", "Legacy", "Memphis", "Finnegan", "Sincere", "Jase", "Issac",
    "Gunnar", "Remy", "Wilson", "Esteban", "Jamison", "Drake", "Kylen", "Zyon", "Flynn", "Lennon",
    "Aarav", "Mauricio", "Wilder", "Bowen", "Franco", "Jay", "Lionel", "Amos", "Raiden", "Russell",
    "Jaxton", "Kaysen", "Judson", "Rylan", "Reed", "Kristopher", "Case", "Titan", "Ezequiel", "Aldo",
    "Chandler", "Scott", "Jamari", "Mathew", "Hank", "Dennis", "Sage", "Callum", "Iker", "Roland",
    "Kellan", "Quincy", "Maximo", "Brennan", "Kason", "Johan", "Benson", "Boston", "Rowen", "Grey",
    "Marco", "Zyaire", "Aden", "Conner", "Malik", "Lorenzo", "Lawrence", "Cain", "Ridge", "Pablo",
    "Luciano", "Westley", "Rhys", "Cassius", "Peyton", "Wells", "Princeton", "Kieran", "Gianni", "Quentin"
]

def test_model_accuracy():
    """Test the model with 1000 names (500 boys + 500 girls)"""
    
    print("=" * 80)
    print("BABY NAME CLASSIFIER - ACCURACY TEST")
    print("=" * 80)
    print(f"\nTesting with {len(BOYS_NAMES)} boy names + {len(GIRLS_NAMES)} girl names = {len(BOYS_NAMES) + len(GIRLS_NAMES)} total names")
    print(f"API endpoint: {API_URL}\n")
    
    # Check if API is running
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        response.raise_for_status()
        print("✅ API is running\n")
    except Exception as e:
        print(f"❌ Error: Could not connect to API at {API_URL}")
        print(f"   Make sure the backend server is running: uvicorn app.main:app")
        print(f"   Error details: {e}")
        return
    
    # Test all names
    all_names = []
    all_labels = []
    
    # Add girl names
    for name in GIRLS_NAMES:
        all_names.append(name)
        all_labels.append("Girl")
    
    # Add boy names
    for name in BOYS_NAMES:
        all_names.append(name)
        all_labels.append("Boy")
    
    print(f"Sending batch prediction requests for {len(all_names)} names...")
    print(f"(splitting into batches of 100 due to API limits)")
    
    # Make batch predictions (max 100 names per request)
    results = []
    batch_size = 100
    try:
        for i in range(0, len(all_names), batch_size):
            batch = all_names[i:i+batch_size]
            print(f"  Processing batch {i//batch_size + 1}/{(len(all_names) + batch_size - 1)//batch_size}...", end=" ")
            response = requests.post(
                f"{API_URL}/predict/batch",
                json={"names": batch},
                timeout=30
            )
            response.raise_for_status()
            batch_results = response.json()["results"]
            results.extend(batch_results)
            print(f"✓ ({len(results)}/{len(all_names)})")
    except Exception as e:
        print(f"\n❌ Error making predictions: {e}")
        return
    
    print(f"✅ All {len(results)} predictions completed!\n")
    
    # Calculate accuracy
    correct = 0
    incorrect = 0
    predictions = []
    
    # Detailed tracking
    boy_as_boy = 0
    boy_as_girl = 0
    girl_as_girl = 0
    girl_as_boy = 0
    
    misclassified_boys = []
    misclassified_girls = []
    
    confidence_scores = []
    
    for i, (result, true_label) in enumerate(zip(results, all_labels)):
        predicted_label = result["label"]
        confidence = result["confidence"]
        name = result["name"]
        
        predictions.append(predicted_label)
        confidence_scores.append(confidence)
        
        if predicted_label == true_label:
            correct += 1
            if true_label == "Boy":
                boy_as_boy += 1
            else:
                girl_as_girl += 1
        else:
            incorrect += 1
            if true_label == "Boy":
                boy_as_girl += 1
                misclassified_boys.append((name, confidence, result["p_girl"], result["p_boy"]))
            else:
                girl_as_boy += 1
                misclassified_girls.append((name, confidence, result["p_girl"], result["p_boy"]))
    
    # Calculate metrics
    total = len(all_names)
    accuracy = (correct / total) * 100
    avg_confidence = sum(confidence_scores) / len(confidence_scores)
    
    # Print results
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    
    print(f"\n📊 OVERALL METRICS:")
    print(f"   Total names tested: {total}")
    print(f"   Correct predictions: {correct}")
    print(f"   Incorrect predictions: {incorrect}")
    print(f"   Accuracy: {accuracy:.2f}%")
    print(f"   Average confidence: {avg_confidence:.2%}")
    
    print(f"\n👦 BOY NAMES ({len(BOYS_NAMES)} total):")
    boy_accuracy = (boy_as_boy / len(BOYS_NAMES)) * 100
    print(f"   Correctly classified as Boy: {boy_as_boy} ({boy_accuracy:.2f}%)")
    print(f"   Incorrectly classified as Girl: {boy_as_girl} ({(boy_as_girl/len(BOYS_NAMES))*100:.2f}%)")
    
    print(f"\n👧 GIRL NAMES ({len(GIRLS_NAMES)} total):")
    girl_accuracy = (girl_as_girl / len(GIRLS_NAMES)) * 100
    print(f"   Correctly classified as Girl: {girl_as_girl} ({girl_accuracy:.2f}%)")
    print(f"   Incorrectly classified as Boy: {girl_as_boy} ({(girl_as_boy/len(GIRLS_NAMES))*100:.2f}%)")
    
    # Show misclassified names
    if misclassified_boys:
        print(f"\n❌ MISCLASSIFIED BOY NAMES ({len(misclassified_boys)}):")
        for name, conf, p_girl, p_boy in sorted(misclassified_boys, key=lambda x: x[1], reverse=True)[:10]:
            print(f"   {name:15s} → Girl (conf: {conf:.2%}, p_girl: {p_girl:.2%}, p_boy: {p_boy:.2%})")
        if len(misclassified_boys) > 10:
            print(f"   ... and {len(misclassified_boys) - 10} more")
    
    if misclassified_girls:
        print(f"\n❌ MISCLASSIFIED GIRL NAMES ({len(misclassified_girls)}):")
        for name, conf, p_girl, p_boy in sorted(misclassified_girls, key=lambda x: x[1], reverse=True)[:10]:
            print(f"   {name:15s} → Boy (conf: {conf:.2%}, p_girl: {p_girl:.2%}, p_boy: {p_boy:.2%})")
        if len(misclassified_girls) > 10:
            print(f"   ... and {len(misclassified_girls) - 10} more")
    
    print("\n" + "=" * 80)
    print(f"✅ FINAL ACCURACY: {accuracy:.2f}%")
    print("=" * 80)
    
    # Summary statistics
    print(f"\n📈 CONFIDENCE STATISTICS:")
    print(f"   Min confidence: {min(confidence_scores):.2%}")
    print(f"   Max confidence: {max(confidence_scores):.2%}")
    print(f"   Average confidence: {avg_confidence:.2%}")
    
    # Save detailed results to file
    output_file = "accuracy_test_results.txt"
    with open(output_file, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("BABY NAME CLASSIFIER - DETAILED TEST RESULTS\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Overall Accuracy: {accuracy:.2f}%\n")
        f.write(f"Boy Accuracy: {boy_accuracy:.2f}%\n")
        f.write(f"Girl Accuracy: {girl_accuracy:.2f}%\n")
        f.write(f"Average Confidence: {avg_confidence:.2%}\n\n")
        
        f.write("MISCLASSIFIED BOY NAMES:\n")
        f.write("-" * 80 + "\n")
        for name, conf, p_girl, p_boy in sorted(misclassified_boys, key=lambda x: x[1], reverse=True):
            f.write(f"{name:20s} → Girl (conf: {conf:.2%}, p_girl: {p_girl:.2%}, p_boy: {p_boy:.2%})\n")
        
        f.write("\nMISCLASSIFIED GIRL NAMES:\n")
        f.write("-" * 80 + "\n")
        for name, conf, p_girl, p_boy in sorted(misclassified_girls, key=lambda x: x[1], reverse=True):
            f.write(f"{name:20s} → Boy (conf: {conf:.2%}, p_girl: {p_girl:.2%}, p_boy: {p_boy:.2%})\n")
    
    print(f"\n📄 Detailed results saved to: {output_file}")

if __name__ == "__main__":
    test_model_accuracy()
