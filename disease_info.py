"""
Agricultural Knowledge Base & Disease Guide for PlantCare AI.
Contains comprehensive metadata for foliar diseases across Tomato, Potato, Pepper,
Apple, Corn, Grape, Strawberry, and more.
"""

# Complete dictionary of the 15 classes directly recognized by the trained CNN model
DISEASE_INFO = {
    "Pepper__bell___Bacterial_spot": {
        "plant": "Pepper",
        "plant_scientific": "Capsicum annuum",
        "condition": "Bacterial Spot",
        "disease": "Pepper Bacterial Spot",
        "is_healthy": False,
        "category": "Pepper",
        "short_description": "A destructive bacterial disease causing dark, water-soaked pustules and rapid defoliation in bell peppers.",
        "pathogen": "Bacterium (Xanthomonas campestris pv. vesicatoria)",
        "symptoms": "Small, water-soaked, dark green lesions on leaves turning necrotic brown with chlorotic yellow halos. Premature leaf dropping exposing fruit to sunscald.",
        "cause": "Warm temperatures (24-30°C), heavy rainfall, high relative humidity (>85%), and overhead irrigation splash.",
        "treatment": "Apply copper-based bactericides combined with Mancozeb at early onset. Remove and safely dispose of heavily infected foliage.",
        "prevention": "Use certified pathogen-free seeds, implement a 2-year crop rotation with non-solanaceous crops, and avoid overhead sprinkler watering."
    },
    "Pepper__bell___healthy": {
        "plant": "Pepper",
        "plant_scientific": "Capsicum annuum",
        "condition": "Healthy Leaf",
        "disease": "Pepper Healthy",
        "is_healthy": True,
        "category": "Pepper",
        "short_description": "Foliage exhibits vigorous physiological health with uniform dark green coloration and absence of pathogens.",
        "pathogen": "None (Healthy Tissue)",
        "symptoms": "Uniform deep green foliage, turgid leaf texture, well-formed venation, no lesions or chlorosis.",
        "cause": "Optimal soil moisture, balanced N-P-K nutrient uptake, and absence of pathogenic inoculum.",
        "treatment": "No remedial action required. Maintain current agronomic schedule.",
        "prevention": "Ensure good soil aeration, balanced fertilization, and routine weekly field scouting."
    },
    "Potato___Early_blight": {
        "plant": "Potato",
        "plant_scientific": "Solanum tuberosum",
        "condition": "Early Blight",
        "disease": "Potato Early Blight",
        "is_healthy": False,
        "category": "Potato",
        "short_description": "A fungal foliar disease characterized by distinct concentric 'target-board' necrotic lesions on mature foliage.",
        "pathogen": "Fungus (Alternaria solani)",
        "symptoms": "Circular to angular dark brown necrotic spots showing concentric rings ('target board' appearance) surrounded by yellow chlorotic halos, typically starting on lower leaves.",
        "cause": "Alternating wet and dry weather, poor plant vigor, low nitrogen levels, and prolonged dew periods.",
        "treatment": "Apply protective fungicides such as Chlorothalonil, Mancozeb, or Azoxystrobin every 7-10 days during warm humid weather.",
        "prevention": "Rotate crops with non-solanaceous species for 3 years, avoid overhead irrigation, ensure adequate nitrogen fertility, and remove potato vines post-harvest."
    },
    "Potato___healthy": {
        "plant": "Potato",
        "plant_scientific": "Solanum tuberosum",
        "condition": "Healthy Leaf",
        "disease": "Potato Healthy",
        "is_healthy": True,
        "category": "Potato",
        "short_description": "Healthy potato canopy displaying optimal vegetative growth and photosynthesis capability.",
        "pathogen": "None (Healthy Tissue)",
        "symptoms": "Lush green compound foliage, robust petioles, absence of chlorotic spots, powdery growth, or necrotic margins.",
        "cause": "Adequate hilling, optimal moisture balance, and clean seed tuber stock.",
        "treatment": "No treatment required. Continue standard hill cultivation and preventive scouting.",
        "prevention": "Maintain proper hilling, monitor for Colorado potato beetle, and practice drip irrigation."
    },
    "Potato___Late_blight": {
        "plant": "Potato",
        "plant_scientific": "Solanum tuberosum",
        "condition": "Late Blight",
        "disease": "Potato Late Blight",
        "is_healthy": False,
        "category": "Potato",
        "short_description": "The catastrophic disease responsible for the Great Irish Famine, causing rapid foliar necrosis and tuber rot.",
        "pathogen": "Oomycete (Phytophthora infestans)",
        "symptoms": "Large, irregular water-soaked pale green spots turning dark purplish-black rapidly. A delicate white mildew/mold appears on the leaf underside under moist conditions.",
        "cause": "Cool, humid, overcast weather (15-20°C) with persistent leaf wetness and wind-blown sporangia.",
        "treatment": "Apply systemic fungicides immediately (Metalaxyl, Dimethomorph, Cyazofamid, or Copper Hydroxide). Destroy severely infected plants promptly to halt spore dispersal.",
        "prevention": "Plant only certified disease-free seed tubers, destroy volunteer potato plants and cull piles, ensure wide row spacing, and monitor disease warning alerts."
    },
    "Tomato_Bacterial_spot": {
        "plant": "Tomato",
        "plant_scientific": "Solanum lycopersicum",
        "condition": "Bacterial Spot",
        "disease": "Tomato Bacterial Spot",
        "is_healthy": False,
        "category": "Tomato",
        "short_description": "A prevalent bacterial infection causing circular necrotic foliar spotting and defoliation in tomatoes.",
        "pathogen": "Bacterium (Xanthomonas spp.)",
        "symptoms": "Small (1-3 mm), dark brown-black circular lesions with greasy or water-soaked borders, frequently surrounded by a yellow halo. Leaves turn brown and drop.",
        "cause": "Prolonged leaf wetness, driving rainstorms, warm temperatures (24-30°C), and contaminated seeds.",
        "treatment": "Spray fixed copper bactericides combined with Mancozeb. Copper resistance can be counteracted with Actigard or bacteriophage sprays.",
        "prevention": "Purchase hot-water treated seeds, sanitize staking tools, avoid handling damp plants, and rotate crops away from solanaceous plants for 2 years."
    },
    "Tomato_Early_blight": {
        "plant": "Tomato",
        "plant_scientific": "Solanum lycopersicum",
        "condition": "Early Blight",
        "disease": "Tomato Early Blight",
        "is_healthy": False,
        "category": "Tomato",
        "short_description": "A chronic fungal blight characterized by concentric rings on older leaves, progressing upwards.",
        "pathogen": "Fungus (Alternaria solani)",
        "symptoms": "Brown to black spots with concentric rings forming a bullseye pattern on older lower leaves. Leaves yellow, die, and drop prematurely, exposing fruit to sunscald.",
        "cause": "Warm temperatures (24-29°C), high humidity, rain splash from soil, and stressed or nitrogen-deficient vines.",
        "treatment": "Apply copper-based fungicides, Chlorothalonil, or bio-fungicides (Bacillus amyloliquefaciens). Prune bottom leaves up to 18 inches off the ground.",
        "prevention": "Stake plants upright, apply clean organic straw mulch to prevent soil splash, and practice 3-year crop rotation."
    },
    "Tomato_healthy": {
        "plant": "Tomato",
        "plant_scientific": "Solanum lycopersicum",
        "condition": "Healthy Leaf",
        "disease": "Tomato Healthy",
        "is_healthy": True,
        "category": "Tomato",
        "short_description": "Healthy tomato foliage with vibrant chlorophyll pigmentation, clear veins, and vigorous shoot growth.",
        "pathogen": "None (Healthy Tissue)",
        "symptoms": "Dark green coloration, crisp serrated leaflets, absence of lesions, spots, or viral curling.",
        "cause": "Optimal photosynthetic conditions, consistent irrigation, and absence of inoculum.",
        "treatment": "No treatment required. Maintain standard organic fertilizing and pruning.",
        "prevention": "Water deeply at base, stake securely, and scout weekly for hornworms and aphids."
    },
    "Tomato_Late_blight": {
        "plant": "Tomato",
        "plant_scientific": "Solanum lycopersicum",
        "condition": "Late Blight",
        "disease": "Tomato Late Blight",
        "is_healthy": False,
        "category": "Tomato",
        "short_description": "An aggressive, fast-moving oomycete infection capable of destroying entire tomato fields in days.",
        "pathogen": "Oomycete (Phytophthora infestans)",
        "symptoms": "Dark, water-soaked, greasy-looking lesions that rapidly expand and turn purplish-black. Fuzzy white fungal sporulation visible on leaf undersides in humid mornings.",
        "cause": "Cool, damp weather (15-22°C), fog, prolonged leaf wetness, and airborne sporangia from neighboring infected fields.",
        "treatment": "Spray preventative/curative fungicides (Chlorothalonil, Mandipropamid, or Copper Hydroxide). Rogue and bag severely infected vines immediately.",
        "prevention": "Grow late-blight resistant cultivars (e.g., Defiant, Mountain Merit), ensure open airflow, avoid overhead sprinklers, and eliminate volunteer potatoes."
    },
    "Tomato_Leaf_Mold": {
        "plant": "Tomato",
        "plant_scientific": "Solanum lycopersicum",
        "condition": "Leaf Mold",
        "disease": "Tomato Leaf Mold",
        "is_healthy": False,
        "category": "Tomato",
        "short_description": "A greenhouse fungal disease producing olive-green velvety patches on leaf undersides.",
        "pathogen": "Fungus (Passalora fulva / Cladosporium fulvum)",
        "symptoms": "Diffuse pale greenish-yellow patches on upper leaf surfaces matching dense olive-green or velvety grayish-brown mold on the undersides.",
        "cause": "High relative humidity (>85%) combined with warm greenhouse temperatures (21-24°C) and poor ventilation.",
        "treatment": "Apply fungicides like Copper octanoate, Chlorothalonil, or sulfur dust. Prune lower canopy foliage to enhance light and airflow.",
        "prevention": "Lower greenhouse humidity below 80% using circulating fans and heating, space plants widely, and drip-irrigate."
    },
    "Tomato_Septoria_leaf_spot": {
        "plant": "Tomato",
        "plant_scientific": "Solanum lycopersicum",
        "condition": "Septoria Leaf Spot",
        "disease": "Tomato Septoria Leaf Spot",
        "is_healthy": False,
        "category": "Tomato",
        "short_description": "A very common fungal spot disease causing numerous tiny circular spots with dark borders and pale centers.",
        "pathogen": "Fungus (Septoria lycopersici)",
        "symptoms": "Numerous circular spots (2-4 mm) with dark brown margins and sunken grayish-white centers dotted with microscopic black specks (pycnidia).",
        "cause": "Warm, wet weather (20-25°C), rainfall splash, and fungal spores overwintering on solanaceous garden debris.",
        "treatment": "Apply bio-fungicides or copper-based sprays every 7-10 days. Strip infected lower leaves off the vine.",
        "prevention": "Mulch soil thoroughly, prune lower leaves touching the ground, disinfect support stakes, and rotate crops."
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "plant": "Tomato",
        "plant_scientific": "Solanum lycopersicum",
        "condition": "Two-Spotted Spider Mite",
        "disease": "Tomato Two-Spotted Spider Mite",
        "is_healthy": False,
        "category": "Tomato",
        "short_description": "Microscopic sap-feeding arachnid pests that cause severe stippling, bronzing, and fine silky webbing.",
        "pathogen": "Arachnid Pest (Tetranychus urticae)",
        "symptoms": "Fine yellow or white stippling (pinpoint speckles) on leaves, foliage bronzing and drying out, accompanied by fine silky webbing under leaves.",
        "cause": "Hot, dry, dusty environmental conditions (>28°C) and broad-spectrum pesticide use that kills beneficial predatory insects.",
        "treatment": "Spray thoroughly with insecticidal soap, neem oil, or horticultural oils covering leaf undersides. Release predatory mites (Phytoseiulus persimilis).",
        "prevention": "Keep plants well-hydrated, suppress dust around planting beds, and avoid synthetic pyrethroids."
    },
    "Tomato__Target_Spot": {
        "plant": "Tomato",
        "plant_scientific": "Solanum lycopersicum",
        "condition": "Target Spot",
        "disease": "Tomato Target Spot",
        "is_healthy": False,
        "category": "Tomato",
        "short_description": "Foliar fungal pathogen producing target-like lesions that cause severe defoliation and fruit lesions.",
        "pathogen": "Fungus (Corynespora cassiicola)",
        "symptoms": "Small brown pinpoint spots with yellow halos expanding into circular lesions with light brown centers and darker concentric rings.",
        "cause": "Warm, humid tropical/subtropical climates with prolonged leaf wetness and dense canopies.",
        "treatment": "Apply strobilurin or triazole fungicides (Azoxystrobin, Pyraclostrobin, Chlorothalonil). Remove infected lower leaves.",
        "prevention": "Improve row spacing to promote air circulation, avoid working in damp fields, and clear crop residues promptly."
    },
    "Tomato__Tomato_mosaic_virus": {
        "plant": "Tomato",
        "plant_scientific": "Solanum lycopersicum",
        "condition": "Tomato Mosaic Virus",
        "disease": "Tomato Mosaic Virus (ToMV)",
        "is_healthy": False,
        "category": "Tomato",
        "short_description": "A highly infectious virus causing mottled leaf patterns, leaf distortion, and severe stunting.",
        "pathogen": "Tobamovirus (Tomato Mosaic Virus)",
        "symptoms": "Mottled patterns of alternating light and dark green, distorted or 'shoestring' fern-like leaflets, and stunted plant development.",
        "cause": "Mechanical transmission through hands, tools, contaminated seed, or tobacco residue.",
        "treatment": "No chemical cure exists for plant viruses. Promptly rogue (dig up and incinerate) infected vines to safeguard surrounding crops.",
        "prevention": "Wash hands with soap or 20% nonfat milk solution before handling plants, sanitize pruning shears, and plant resistant varieties (marked with 'T' or 'ToMV')."
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "plant": "Tomato",
        "plant_scientific": "Solanum lycopersicum",
        "condition": "Tomato Yellow Leaf Curl Virus",
        "disease": "Tomato Yellow Leaf Curl Virus (TYLCV)",
        "is_healthy": False,
        "category": "Tomato",
        "short_description": "A devastating whitefly-transmitted virus causing dramatic upward leaf curling and stunted bushiness.",
        "pathogen": "Begomovirus (Transmitted by Bemisia tabaci / Silverleaf Whitefly)",
        "symptoms": "Severe upward cupping and curling of leaflets, pronounced chlorosis (yellowing) along margins, reduced leaf size, and aborted blossoms.",
        "cause": "Infestation by whiteflies in warm, dry weather. The virus multiplies rapidly inside the plant's vascular tissue.",
        "treatment": "No cure for infected plants. Rogue infected specimens immediately. Control whitefly populations with insecticidal soap or imidacloprid.",
        "prevention": "Install fine 50-mesh insect screens in greenhouses, place yellow sticky traps, use reflective silver mulches, and plant TYLCV-resistant hybrids."
    }
}

# Extended catalog for the comprehensive Disease Guide covering additional crops
ADDITIONAL_DISEASE_GUIDE = [
    {
        "plant": "Apple",
        "disease": "Apple Scab",
        "category": "Apple",
        "is_healthy": False,
        "short_description": "A major fungal disease causing olive-green to black velvety spots on leaves and fruit, causing premature defoliation.",
        "pathogen": "Fungus (Venturia inaequalis)",
        "symptoms": "Olive-green, velvety, circular spots on leaves that turn brown and corky with age. Leaves turn yellow and drop.",
        "cause": "Cool, wet spring weather during bud break and leaf expansion.",
        "treatment": "Apply protective fungicides such as Captan, Mancozeb, or myclobutanil during early spring leaf emergence.",
        "prevention": "Rake and destroy fallen leaves in autumn, prune tree canopies to improve airflow and sunlight, and plant resistant apple varieties."
    },
    {
        "plant": "Apple",
        "disease": "Apple Cedar Rust",
        "category": "Apple",
        "is_healthy": False,
        "short_description": "A heteroecious rust fungus requiring both apple and eastern red cedar trees to complete its life cycle.",
        "pathogen": "Fungus (Gymnosporangium juniperi-virginianae)",
        "symptoms": "Bright yellow-orange circular lesions on upper leaf surfaces, with tube-like spore structures forming on the underside.",
        "cause": "Proximity to cedar or juniper trees in rainy spring conditions.",
        "treatment": "Apply sterol-inhibiting fungicides (Myclobutanil) when orange gelatinous galls appear on nearby cedars.",
        "prevention": "Remove nearby wild cedar trees within 1 mile if possible, and select resistant cultivars such as Liberty or Freedom."
    },
    {
        "plant": "Corn",
        "disease": "Corn Northern Leaf Blight",
        "category": "Corn",
        "is_healthy": False,
        "short_description": "A foliar fungal disease producing large cigar-shaped necrotic lesions that impair grain filling.",
        "pathogen": "Fungus (Exserohilum turcicum)",
        "symptoms": "Long, elliptical, grayish-green to tan lesions (cigar-shaped, 1-6 inches long) that form parallel to leaf margins.",
        "cause": "Moderate temperatures (18-27°C) with prolonged morning dew and overcast conditions.",
        "treatment": "Apply foliar strobilurin or triazole fungicides at tassel emergence if disease threshold is reached.",
        "prevention": "Select resistant corn hybrids, practice 2-year crop rotation, and till crop residue to accelerate decomposition."
    },
    {
        "plant": "Corn",
        "disease": "Corn Common Rust",
        "category": "Corn",
        "is_healthy": False,
        "short_description": "Fungal rust producing powdery cinnamon-brown pustules across both leaf surfaces.",
        "pathogen": "Fungus (Puccinia sorghi)",
        "symptoms": "Small, powdery, cinnamon-brown to dark orange pustules distributed across both upper and lower leaf surfaces.",
        "cause": "Cool, humid weather (15-25°C) and wind-borne fungal urediniospores from southern regions.",
        "treatment": "Apply fungicides containing Pyraclostrobin or Propiconazole before silking stage.",
        "prevention": "Plant rust-resistant seed hybrids and maintain optimal soil fertility."
    },
    {
        "plant": "Grape",
        "disease": "Grape Black Rot",
        "category": "Grape",
        "is_healthy": False,
        "short_description": "A destructive fungal pathogen causing leaf spotting and shriveling of grapes into black mummies.",
        "pathogen": "Fungus (Guignardia bidwellii)",
        "symptoms": "Reddish-brown circular spots on leaves with tiny black pycnidia pimples. Berries turn dark, shrivel, and dry into hard black mummies.",
        "cause": "Warm (20-27°C) rainy weather during spring and early summer.",
        "treatment": "Apply fungicides like Mancozeb, Captan, or Myclobutanil from bud break until veraison.",
        "prevention": "Prune out and destroy mummified grape clusters and infected canes during dormant season."
    },
    {
        "plant": "Strawberry",
        "disease": "Strawberry Leaf Scorch",
        "category": "Strawberry",
        "is_healthy": False,
        "short_description": "Foliar disease producing purple-bordered spots that coalesce and cause severe scorching.",
        "pathogen": "Fungus (Diplocarpon earlianum)",
        "symptoms": "Small, irregular purple spots on upper leaf surfaces that enlarge and fuse, causing leaf margins to curl and dry as if scorched.",
        "cause": "Extended leaf wetness, overhead irrigation, and moderate temperatures.",
        "treatment": "Apply copper fungicides or Captan at early bloom. Remove dead strawberry leaves post-harvest.",
        "prevention": "Plant in full sun with well-draining raised beds, use drip irrigation, and renovate beds annually."
    }
]


def get_disease_details(raw_class):
    """Returns complete diagnostic metadata for a raw class name."""
    if raw_class in DISEASE_INFO:
        return DISEASE_INFO[raw_class].copy()

    # Fallback formatting for unmapped classes
    cleaned = raw_class.replace("___", " - ").replace("__", " - ").replace("_", " ")
    is_healthy = "healthy" in raw_class.lower()
    return {
        "plant": "Plant",
        "plant_scientific": "Plantae",
        "condition": cleaned,
        "disease": cleaned,
        "is_healthy": is_healthy,
        "category": "General",
        "short_description": "Foliar specimen analyzed by the convolutional neural network.",
        "pathogen": "None (Healthy)" if is_healthy else "Pathogenic Organism",
        "symptoms": "Foliar variation observed." if not is_healthy else "Normal leaf morphology.",
        "cause": "Environmental factors and inoculum." if not is_healthy else "Favorable growing conditions.",
        "treatment": "Consult local agricultural extension service." if not is_healthy else "No treatment required.",
        "prevention": "Ensure good drainage, balanced nutrition, and sanitization.",
        "raw_class": raw_class
    }


def get_all_disease_guide():
    """Returns the comprehensive list of all diseases for the Disease Guide page."""
    guide = []
    # Add all 15 trained model classes
    for key, data in DISEASE_INFO.items():
        item = data.copy()
        item["is_model_supported"] = True
        guide.append(item)

    # Add extended crops
    for data in ADDITIONAL_DISEASE_GUIDE:
        item = data.copy()
        item["is_model_supported"] = False
        guide.append(item)

    return guide
