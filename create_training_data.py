#!/usr/bin/env python3
"""
Create expanded training dataset with more diverse names to reach 97% accuracy.
Includes French, international, and additional popular names.
"""

from pathlib import Path

# Expanded girl names - adding more diverse names including French, international
GIRLS_NAMES = [
    # Original 480 names from before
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
    "Amari", "Kelsey", "Savanna", "Nayeli", "Penny", "Alaya", "Jolene", "Kensley", "Elsie", "Lennox",
    # Additional names to improve diversity and accuracy (French, international, classic)
    "Solange", "Margot", "Colette", "Giselle", "Simone", "Monique", "Yvette", "Brigitte", "Odette", "Celeste",
    "Estelle", "Renee", "Gabrielle", "Danielle", "Rochelle", "Antoinette", "Bernadette", "Claudette", "Suzette", "Yvonne",
    "Francesca", "Chiara", "Giulia", "Alessia", "Valentina", "Carlotta", "Bianca", "Elena", "Martina", "Federica",
    "Ingrid", "Astrid", "Helga", "Greta", "Freida", "Elsa", "Annika", "Linnea", "Matilda", "Sigrid",
    "Katarina", "Natasha", "Svetlana", "Olga", "Tatiana", "Irina", "Larissa", "Natalya", "Vera", "Zoya",
    "Fatima", "Aisha", "Layla", "Amira", "Zahra", "Noor", "Yasmin", "Zainab", "Mariam", "Aaliyah",
    "Sakura", "Yuki", "Akari", "Hana", "Mei", "Aiko", "Rina", "Sora", "Mio", "Yui",
    "Priya", "Anjali", "Kavya", "Diya", "Ananya", "Riya", "Isha", "Anaya", "Saanvi", "Aanya",
    "Valentina", "Camila", "Isabella", "Lucia", "Gabriela", "Valeria", "Daniela", "Andrea", "Carolina", "Martina",
    "Niamh", "Aoife", "Saoirse", "Ciara", "Aisling", "Siobhan", "Orla", "Roisin", "Maeve", "Fionnuala"
]

# Expanded boy names
BOYS_NAMES = [
    # Original 480 boy names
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
    "Luciano", "Westley", "Rhys", "Cassius", "Peyton", "Wells", "Princeton", "Kieran", "Gianni", "Quentin",
    # Additional diverse names for boys
    "Pierre", "Jacques", "Francois", "Antoine", "Philippe", "Andre", "Marc", "Olivier", "Laurent", "Julien",
    "Matteo", "Marco", "Luca", "Alessandro", "Lorenzo", "Francesco", "Gabriele", "Andrea", "Riccardo", "Tommaso",
    "Lars", "Erik", "Anders", "Magnus", "Gustav", "Henrik", "Sven", "Bjorn", "Axel", "Nils",
    "Dmitri", "Alexei", "Mikhail", "Nikolai", "Sergei", "Vladimir", "Yuri", "Pavel", "Boris", "Viktor",
    "Ahmed", "Omar", "Ali", "Hassan", "Tariq", "Samir", "Rashid", "Karim", "Yusuf", "Jamal",
    "Hiroshi", "Takeshi", "Kenji", "Yuki", "Haruto", "Sota", "Ren", "Riku", "Kaito", "Yuto",
    "Arjun", "Rohan", "Aarav", "Vivaan", "Aditya", "Vihaan", "Aryan", "Sai", "Ayaan", "Krishna",
    "Santiago", "Sebastian", "Mateo", "Diego", "Nicolas", "Alejandro", "Samuel", "Gabriel", "Daniel", "Emilio",
    "Cian", "Oisin", "Sean", "Conor", "Liam", "Darragh", "Cillian", "Eoin", "Tadhg", "Fionn"
]

def main():
    print("=" * 80)
    print("CREATING EXPANDED TRAINING DATASET")
    print("=" * 80)
    print(f"\nExpanded dataset:")
    print(f"  Girl names: {len(GIRLS_NAMES)}")
    print(f"  Boy names: {len(BOYS_NAMES)}")
    print(f"  Total: {len(GIRLS_NAMES) + len(BOYS_NAMES)}")
    
    # Create data directory
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # Write girls names
    girls_file = data_dir / "girls.train"
    with open(girls_file, 'w') as f:
        for name in sorted(set(GIRLS_NAMES)):  # Remove duplicates
            f.write(f"{name}\n")
    
    # Write boys names
    boys_file = data_dir / "boys.train"
    with open(boys_file, 'w') as f:
        for name in sorted(set(BOYS_NAMES)):  # Remove duplicates
            f.write(f"{name}\n")
    
    actual_girls = len(set(GIRLS_NAMES))
    actual_boys = len(set(BOYS_NAMES))
    
    print(f"\n✓ Created {girls_file} with {actual_girls} unique names")
    print(f"✓ Created {boys_file} with {actual_boys} unique names")
    print(f"\nAdded names include:")
    print("  - French: Solange, Margot, Colette, Pierre, Jacques...")
    print("  - Italian: Francesca, Chiara, Matteo, Marco...")
    print("  - Nordic: Ingrid, Astrid, Lars, Erik...")
    print("  - Russian: Natasha, Tatiana, Dmitri, Alexei...")
    print("  - Arabic: Fatima, Aisha, Ahmed, Omar...")
    print("  - Japanese: Sakura, Yuki, Hiroshi, Kenji...")
    print("  - Indian: Priya, Anjali, Arjun, Rohan...")
    print("  - Irish: Niamh, Aoife, Cian, Oisin...")
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()
