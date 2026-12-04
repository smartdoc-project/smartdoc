# Random French administrative text for synthetic pages.
import numpy as np

FIRST_NAMES = (
    "Camille",
    "Louis",
    "Inès",
    "Hugo",
    "Léa",
    "Mathis",
    "Chloé",
    "Nathan",
    "Élodie",
    "Théo",
    "Manon",
    "Jules",
    "Sarah",
    "Gabriel",
    "Zoé",
    "Raphaël",
    "Anaïs",
    "Noé",
)
LAST_NAMES = (
    "Martin",
    "Bernard",
    "Dubois",
    "Lefèvre",
    "Moreau",
    "Girard",
    "Bonnet",
    "Lambert",
    "Fontaine",
    "Rousseau",
    "Chevalier",
    "Garnier",
    "Faure",
    "Mercier",
    "Blanchard",
)
CITIES = (
    "Lyon",
    "Nantes",
    "Rouen",
    "Dijon",
    "Rennes",
    "Lille",
    "Bordeaux",
    "Grenoble",
    "Toulouse",
    "Strasbourg",
    "Angers",
    "Brest",
    "Limoges",
    "Nancy",
    "Besançon",
)
COMPANIES = (
    "Atelier Rivage",
    "Bureau Sillage",
    "Cobalt Services",
    "Maison Azur",
    "Nordis Conseil",
    "Ferronnerie Delmas",
    "Optima Logistique",
    "Groupe Verdier",
    "Imprimerie du Port",
    "Élan Ingénierie",
    "Sud Énergies",
    "Cabinet Morel & Associés",
    "Transports Gaillard",
)
STREETS = (
    "rue des Tilleuls",
    "avenue des Lilas",
    "rue des Ateliers",
    "boulevard Voltaire",
    "place de la République",
    "chemin des Écoliers",
    "rue du Général-Leclerc",
    "allée des Peupliers",
    "quai de la Fosse",
    "impasse des Glycines",
)
DEPARTMENTS = (
    "comptable",
    "administratif",
    "technique",
    "juridique",
    "des achats",
    "logistique",
    "client",
    "des ressources humaines",
)
ITEMS = (
    "Contrôle de conformité",
    "Maintenance annuelle",
    "Frais de déplacement",
    "Mise à jour des équipements",
    "Révision du dossier",
    "Préparation des annexes",
    "Audit énergétique",
    "Remplacement de pièces",
    "Licence logicielle (12 mois)",
    "Formation du personnel",
    "Location de matériel",
    "Transport et livraison",
    "Étude préalable",
    "Assistance téléphonique",
    "Nettoyage des locaux",
    "Fournitures de bureau",
    "Installation sur site",
    "Expertise technique",
)
SUBJECTS = (
    "Le prestataire",
    "Le client",
    "La société",
    "Le service {department}",
    "L’équipe technique",
    "Le responsable du site",
    "Le bénéficiaire",
    "Chaque partie",
    "L’entreprise {company}",
    "{name}",
    "Le signataire",
    "Notre établissement",
)
VERBS = (
    "transmet",
    "confirme",
    "valide",
    "prépare",
    "conserve",
    "vérifie",
    "réceptionne",
    "communique",
    "s’engage à fournir",
    "doit retourner",
    "accepte",
    "met à disposition",
    "pourra modifier",
    "examinera",
    "règle",
    "archive",
    "signale",
)
OBJECTS = (
    "les pièces justificatives",
    "le bon de commande n° {number}",
    "l’avenant n° {small}",
    "le relevé du {date}",
    "la somme de {amount}",
    "le procès-verbal de réception",
    "les informations demandées",
    "une copie signée du présent document",
    "le devis référencé {reference}",
    "l’ensemble des factures",
    "les clés du local",
    "le planning d’intervention",
    "{small} exemplaires originaux",
    "les conditions générales",
)
COMPLEMENTS = (
    "avant le {date}",
    "dans un délai de {small} jours",
    "conformément à l’article {small}",
    "auprès du service {department}",
    "sous réserve de validation",
    "par courrier recommandé",
    "à l’adresse indiquée ci-dessus",
    "dès réception de la présente",
    "sans frais supplémentaires",
    "pour la période du {date} au {date}",
    "selon les modalités prévues",
    "à {city}",
    "en deux exemplaires",
    "au plus tard le {date}",
    "par virement bancaire",
)
CONNECTORS = (
    "En outre,",
    "Par ailleurs,",
    "À défaut,",
    "Dans ce cas,",
    "De plus,",
    "Enfin,",
    "Toutefois,",
    "Le cas échéant,",
    "En conséquence,",
    "À ce titre,",
)
STAMPS = (
    "PAYÉ",
    "REÇU",
    "COPIE",
    "URGENT",
    "CONFIDENTIEL",
    "ARCHIVÉ",
    "VALIDÉ",
    "ORIGINAL",
)


def pick(rng: np.random.Generator, values):
    return values[int(rng.integers(len(values)))]


def name(rng: np.random.Generator) -> str:
    return f"{pick(rng, FIRST_NAMES)} {pick(rng, LAST_NAMES)}"


def date(rng: np.random.Generator) -> str:
    return f"{rng.integers(1, 29):02d}/{rng.integers(1, 13):02d}/{rng.integers(2019, 2027)}"


def amount(rng: np.random.Generator) -> str:
    euros = int(rng.integers(12, 98000))
    thousands = f"{euros:,}".replace(",", " ")
    return f"{thousands},{rng.integers(0, 100):02d} €"


def address(rng: np.random.Generator) -> str:
    return f"{rng.integers(1, 200)} {pick(rng, STREETS)}, {rng.integers(10, 96)}{rng.integers(0, 1000):03d} {pick(rng, CITIES)}"


def fill(rng: np.random.Generator, template: str) -> str:
    values = {
        "department": lambda: pick(rng, DEPARTMENTS),
        "company": lambda: pick(rng, COMPANIES),
        "name": lambda: name(rng),
        "number": lambda: str(rng.integers(1000, 999999)),
        "small": lambda: str(rng.integers(2, 31)),
        "date": lambda: date(rng),
        "amount": lambda: amount(rng),
        "reference": lambda: (
            f"{pick(rng, 'ABCDEFGHJKLMNPRSTUVWXYZ')}{rng.integers(100, 10000)}-{rng.integers(10, 100)}"
        ),
        "city": lambda: pick(rng, CITIES),
    }
    while "{" in template:
        start = template.index("{")
        end = template.index("}", start)
        template = (
            template[:start] + values[template[start + 1 : end]]() + template[end + 1 :]
        )
    return template


def sentence(rng: np.random.Generator) -> str:
    parts = [
        pick(rng, SUBJECTS),
        pick(rng, VERBS),
        pick(rng, OBJECTS),
        pick(rng, COMPLEMENTS),
    ]
    if rng.random() < 0.35:
        parts.append(f"et {pick(rng, COMPLEMENTS)}")
    text = fill(rng, " ".join(parts)) + "."
    if rng.random() < 0.25:
        if text.split()[0] in (
            "Le",
            "La",
            "L’équipe",
            "L’entreprise",
            "Chaque",
            "Notre",
        ):
            text = text[0].lower() + text[1:]
        text = f"{pick(rng, CONNECTORS)} {text}"
    return text


def paragraph(rng: np.random.Generator, sentences: tuple[int, int] = (2, 5)) -> str:
    return " ".join(sentence(rng) for _ in range(int(rng.integers(*sentences))))
