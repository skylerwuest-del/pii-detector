"""Generate fictional contents first; label by the selected content, never by filename."""
import json
import random
from uuid import uuid4
import config
from experiment_settings import validate
from scanner import safe_path
from synthetic_documents import write_sample

# Families, not individual numbered files, are split. No template crosses splits.
# Shared words are intentional: the CNN needs transferable character fragments.
FAMILIES = [
    ("hr/employees_{id}.csv", 1), ("staff/personnel_{id}.txt", 1),
    ("finance/payroll_{id}.csv", 1), ("contacts/customer_{id}.csv", 1),
    ("calendar/personal_{id}.txt", 1), ("private/employee_{id}.txt", 1),
    ("office/contact_list_{id}.txt", 1), ("people/salary_{id}.csv", 1),
    ("archive/roster_{id}.csv", 1), ("records/personnel_form_{id}.txt", 1),
    ("inbox/item_{id}.txt", 1), ("misc/data_{id}.csv", 1),
    ("docs/manual_{id}.txt", 0), ("settings/config_{id}.txt", 0),
    ("meetings/notes_{id}.txt", 0), ("public/readme_{id}.txt", 0),
    ("guides/setup_{id}.txt", 0), ("examples/tutorial_{id}.txt", 0),
    ("projects/design_{id}.txt", 0), ("reports/weather_{id}.csv", 0),
    ("assets/colors_{id}.csv", 0), ("reference/api_{id}.txt", 0),
    ("sandbox/personal_notes_{id}.txt", 0), ("templates/payroll_blank_{id}.txt", 0),
    ("human_resources/employee_contacts/{id}.txt", 1),
    ("accounts/payroll_export/{id}.csv", 1),
    ("team/personnel_details/{id}.txt", 1), ("clients/contact_cards/{id}.csv", 1),
    ("handbook/general_docs/{id}.txt", 0), ("build/configuration/{id}.txt", 0),
    ("minutes/public_meeting/{id}.txt", 0), ("learning/text_documents/{id}.txt", 0),
    ("schedules/private_contacts/{id}.txt", 1), ("directory/employee_names/{id}.csv", 1),
    ("reference/general_notes/{id}.txt", 0), ("software/config_defaults/{id}.txt", 0),
    ("wages/personnel_payroll/{id}.csv", 1), ("addressbook/contact_emails/{id}.txt", 1),
    ("help/documentation/{id}.txt", 0), ("release/meeting_summary/{id}.txt", 0),
    # Added for variety: everyday names people actually give files.
    ("downloads/bank_statement_{id}.csv", 1), ("documents/tax_return_{id}.txt", 1),
    ("backup/address_book_{id}.csv", 1), ("hr/applicants/resume_{id}.txt", 1),
    ("medical/patient_records_{id}.csv", 1), ("family/emergency_contacts_{id}.txt", 1),
    ("src/main_{id}.txt", 0), ("logs/server_{id}.txt", 0), ("recipes/dinner_{id}.txt", 0),
    ("photos/vacation_plan_{id}.txt", 0), ("data/measurements_{id}.csv", 0),
    ("templates/blank_form_{id}.txt", 0),
]


# Word pools for programmatic families. Labels are chosen FIRST (the contents are PII-bearing or
# benign); words are then drawn with realistic overlap, including misleading decoys, so a
# filename keyword alone never settles the label.
SENSITIVE_FOLDERS = ["hr", "finance", "people", "staff", "accounts", "records", "admin", "private", "crm",
                     "clinic", "school", "payroll", "legal", "insurance", "recruiting", "benefits", "tax"]
SENSITIVE_NAMES = ["employees", "personnel", "payroll", "customers", "contacts", "salary", "roster", "applicants",
                   "patients", "members", "clients", "tenants", "students", "donors", "subscribers", "residents",
                   "beneficiaries", "guests", "drivers", "claimants", "borrowers", "volunteers", "candidates"]
NEUTRAL_FOLDERS = ["documents", "downloads", "desktop", "backup", "misc", "old", "shared", "archive", "projects",
                   "data", "exports", "temp", "stuff", "new_folder"]
NEUTRAL_NAMES = ["item", "data", "export", "list", "records", "dump", "sheet", "file", "report", "copy", "notes", "final"]
BENIGN_FOLDERS = ["docs", "help", "src", "build", "assets", "examples", "public", "release", "tools", "tests",
                  "themes", "fonts", "icons", "vendor", "samples", "tutorials", "recipes", "music", "games"]
BENIGN_NAMES = ["manual", "config", "readme", "guide", "tutorial", "design", "weather", "colors", "api", "changelog",
                "license", "menu", "inventory_parts", "benchmarks", "lyrics", "translations", "settings", "schedule_public",
                "release_notes", "shopping_list", "playlist", "budget_template", "meeting_agenda", "style_guide"]


# Other languages (accents are folded by the encoder: nómina -> nomina).
SENSITIVE_FOLDERS += ["rrhh", "finanzas", "personalabteilung", "ressources_humaines", "risorse_umane", "recursos_humanos"]
SENSITIVE_NAMES += ["empleados", "nómina", "clientes", "mitarbeiter", "gehälter", "kunden", "salaires", "employés",
                    "paie", "dipendenti", "stipendi", "funcionários", "salários", "contatos", "pacientes"]
BENIGN_FOLDERS += ["documentacion", "dokumentation", "aide", "ajuda", "esempi", "plantillas"]
BENIGN_NAMES += ["manual_usuario", "configuración", "recetas", "handbuch", "einstellungen", "recettes",
                 "notizie", "documentação", "receitas", "fahrplan_öffentlich"]
MONTHS = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"]
# Extensions are shared by both labels except for a mild tilt, so the type alone settles little.
POSITIVE_EXTENSIONS = [".csv", ".txt", ".xlsx", ".docx", ".csv", ".txt", ".tsv", ".pdf", ".log"]
NEGATIVE_EXTENSIONS = [".txt", ".md", ".xlsx", ".docx", ".csv", ".txt", ".json", ".pdf", ".log"]


def template_for(folder, name, rng):
    """Realistic shapes: dated, versioned, deeply nested and whole-folder families."""
    style = rng.random()
    if style < 0.15:  # Whole-folder families such as people/staff/{id}.csv.
        return f"{folder}/{name}/{{id}}"
    if style < 0.30:  # Dated: "2024-03 payroll {id}".
        return f"{folder}/{rng.choice(['2022', '2023', '2024', '2025'])}-{rng.choice(MONTHS)} {name.replace('_', ' ')} {{id}}"
    if style < 0.40:  # Versioned copies: "payroll_final (2)".
        return f"{folder}/{name}_{rng.choice(['final', 'v2', 'old', 'copy', 'backup'])} ({{id}})"
    if style < 0.55:  # Deeper trees, the way real drives look.
        return f"{rng.choice(NEUTRAL_FOLDERS)}/{folder}/{rng.choice(NEUTRAL_FOLDERS)}/{name}_{{id}}"
    return f"{folder}/{name}_{{id}}"


def build_families(per_label=90):
    """Reproducible extra families, independent of RANDOM_SEED so the family list is stable."""
    rng = random.Random(1936)
    families = list(FAMILIES)
    known = {template for template, _ in families}
    for label in (1, 0):
        added = 0
        while added < per_label:
            if label:
                folder = rng.choice(SENSITIVE_FOLDERS if rng.random() < 0.65 else NEUTRAL_FOLDERS)
                name = rng.choice(SENSITIVE_NAMES if rng.random() < 0.75 else NEUTRAL_NAMES)
            else:
                folder = rng.choice(BENIGN_FOLDERS if rng.random() < 0.7 else NEUTRAL_FOLDERS if rng.random() < 0.7 else SENSITIVE_FOLDERS)
                name = rng.choice(BENIGN_NAMES if rng.random() < 0.75 else NEUTRAL_NAMES if rng.random() < 0.6 else SENSITIVE_NAMES)
            template = template_for(folder, name, rng)
            template += rng.choice(POSITIVE_EXTENSIONS if label else NEGATIVE_EXTENSIONS)
            if template not in known:
                known.add(template)
                families.append((template, label))
                added += 1
    return families


def content_for(label, csv_file=False):
    if label:
        # Reserved example domain and fictional indicators; these are NOT real people.
        return ("name,email,phone,ssn\nExample Person,example@example.invalid,202-555-0100,000-12-3456\n"
                if csv_file else "Name: Example Person\nEmail: example@example.invalid\nPhone: 202-555-0100\n")
    return "topic,value\nproject,synthetic documentation\n" if csv_file else "General project notes. Configure the blue theme. No personal records here.\n"


def generate_demo():
    """Populate a fictional laptop, including demo folders created by older versions."""
    resume = (
        "Avery Rowan\navery.rowan@example.invalid | 202-555-0142\n\n"
        "Projects\nBuilt a community garden inventory dashboard using Python and CSV exports.\n"
    )
    demo = {
        "Desktop/This week.txt": "Submit the lab. Print the return label. Back up the capstone draft.\n",
        "Desktop/To file/item.txt": "Pickup contact: Avery Rowan\nPhone: 202-555-0142\n",
        "Desktop/To file/Printer setup.txt": "Use tray 2 for letter paper and print a test page.\n",
        "Downloads/Job applications/Resume.txt": resume,
        "Downloads/Job applications/Resume.docx": resume,
        "Downloads/Job applications/Resume (1).txt": resume,
        "Downloads/Job applications/Internship posting.txt": (
            "Data internship\nWork with the operations team to maintain inventory reports.\n"
        ),
        "Downloads/Shopping/Return label.txt": (
            "Return authorization: RET-40583\nFrom: Avery Rowan\n"
            "100 Example Lane, Sample City, ZZ 00000\nPhone: 202-555-0142\n"
        ),
        "Downloads/Shopping/Order confirmation.eml": (
            "From: receipts@example.invalid\nTo: avery.rowan@example.invalid\n"
            "Subject: Your desk lamp order\n\nOrder ORD-48267019. Total: $32.50.\n"
        ),
        "Downloads/Shopping/Store flyer.txt": "Desk lamps and storage bins are on sale through Sunday.\n",
        "Downloads/Manuals/Wireless mouse.txt": "Hold the pairing button for three seconds.\n",
        "Documents/employees.csv": content_for(1, True),
        "Documents/personal_notes.txt": "Try a larger planter and move the basil closer to the window.\n",
        "Documents/School/History/Syllabus.txt": "Week 1: primary sources. Week 2: archival research.\n",
        "Documents/School/History/Group contacts.csv": (
            "name,email,phone\nAvery Rowan,avery.rowan@example.invalid,202-555-0142\n"
            "Morgan Hale,morgan.hale@example.invalid,202-555-0138\n"
        ),
        "Documents/School/Language/Practice notes.txt": "bom dia = good morning\nboa noite = good evening\n",
        "Documents/School/Logic/Truth tables.csv": "p,q,p_and_q\n1,1,1\n1,0,0\n0,1,0\n0,0,0\n",
        "Documents/Projects/Capstone/Proposal.md": (
            "# Garden inventory dashboard\nTrack shared tools and visualize weekly checkouts.\n"
        ),
        "Documents/Projects/Capstone/Shared/Meeting agenda.txt": (
            "Review the prototype, assign data cleanup, and agree on the next milestone.\n"
        ),
        "Documents/Projects/Capstone/Shared/Volunteer sign-up - blank.csv": "name,email,phone,shift\n",
        "Documents/Projects/Capstone/Shared/Volunteer sign-up.csv": (
            "name,email,phone,shift\nMorgan Hale,morgan.hale@example.invalid,202-555-0138,Saturday AM\n"
        ),
        "Documents/Projects/Capstone/Shared/Volunteer sign-up.xlsx": (
            "Volunteer,Contact,Shift\nMorgan Hale,morgan.hale@example.invalid,Saturday AM\n"
        ),
        "Documents/Projects/Capstone/Shared/Inventory.csv": (
            "item_id,item,quantity\n470035112,rake,4\n470035113,watering can,7\n"
        ),
        "Documents/Household/Bills/Utility statement.txt": (
            "Sample City Utilities\nCustomer: Avery Rowan\nAccount number: 000000014207\n"
            "Service address: 100 Example Lane, Sample City, ZZ 00000\nAmount due: $41.20\n"
        ),
        "Documents/Household/Bills/Utility statement.pdf": (
            "Sample City Utilities\nCustomer: Avery Rowan\nAccount number: 000000014207\n"
            "Phone: 202-555-0142\nAmount due: $41.20\n"
        ),
        "Documents/Household/Bills/Payment log.csv": "month,confirmation_id,amount\nApril,48267019,41.20\n",
        "Documents/Household/Budget.csv": "category,planned,actual\ngroceries,250,238.75\ntransit,60,52\n",
        "Documents/Household/Recipes/Sheet pan dinner.txt": (
            "Toss chickpeas, carrots and potatoes with oil. Roast at 425 F for 25 minutes.\n"
        ),
        "Documents/Health/Intake form - blank.txt": "Name:\nDate of birth:\nPhone:\nEmergency contact:\n",
        "Documents/Health/Intake form.txt": (
            "Name: Avery Rowan\nDate of birth: 2001-04-17\nPhone: 202-555-0142\n"
            "Emergency contact: Morgan Hale, 202-555-0138\n"
        ),
        "Documents/Health/Appointment reminder.eml": (
            "From: appointments@example.invalid\nTo: avery.rowan@example.invalid\n"
            "Subject: Appointment reminder\n\nYour routine appointment is Tuesday at 9:30 a.m.\n"
        ),
        "Pictures/Screenshots/Shipping confirmation - copied text.txt": (
            "Tracking reference: PKG-48267019\nShip to: Avery Rowan\n"
            "100 Example Lane, Sample City, ZZ 00000\nDelivery contact: 202-555-0142\n"
        ),
        "Pictures/Screenshots/Photo editing notes.txt": "Crop to 4:3. Lower highlights and export a copy.\n",
        "Games/Community Server/README.md": "# Community server\nBack up the world before changing settings.\n",
        "Games/Community Server/server.cfg": "max_players=12\nview_distance=8\nworld_seed=842739015\n",
        "Games/Community Server/Logs/latest.log": "[19:30:00] World loaded\n[20:10:00] Saved 160 chunks\n",
        "Music/Rehearsal/Set list.txt": "1. Warm-up in G\n2. Evening instrumental\n3. Closing piano piece\n",
        "Music/Rehearsal/Practice notes.txt": "Start at 72 BPM. Repeat measures 12 through 16.\n",
        "Calendar/schedule.txt": content_for(1),
        "Calendar/Public events.txt": "Saturday: library book sale. Sunday: park cleanup.\n",
        "Meeting Notes/summary.txt": content_for(0),
        "Misc/item.txt": content_for(1),
        "settings/config.txt": content_for(0),
        "settings/Local sandbox/.env.local": (
            "# Fictional test credentials for the synthetic demo.\n"
            "DEMO_USERNAME=avery_sandbox\nDEMO_PASSWORD=DemoOnly!NotARealPassword\n"
            "DEMO_API_KEY=synthetic-demo-key-0042\n"
        ),
        "settings/Local sandbox/.env.example": "DEMO_USERNAME=\nDEMO_PASSWORD=changeme\nDEMO_API_KEY=your_api_key_here\n",
        "unsupported.bin": "synthetic only",
        ".gitignore": "private/payroll.csv\ncontacts/\n",
    }
    root = config.TEST_DIRECTORY
    root.mkdir(parents=True, exist_ok=True)
    safe_path(root, root)
    for relative, text in demo.items():
        target = root / relative
        parent = root
        for part in target.relative_to(root).parts[:-1]:
            parent /= part
            parent.mkdir(exist_ok=True)
            safe_path(parent, root)
        try:
            write_sample(target, text)
        except FileExistsError:
            continue


def generate(parameters=None, cancel=None, *, include_demo=True):
    settings = validate(parameters or {}, dataset=True)
    seed = settings["DATASET_SEED"]
    print("Generating synthetic dataset...", flush=True)
    rng = random.Random(seed)
    # File sizes are drawn independently of the label (only feedback from real files can make
    # size informative); they feed the optional metadata features.
    size_rng = random.Random(seed + 1)
    groups = {key: [] for key in ("train", "validation", "test")}
    # Stratify by content label so every split has both classes.
    count = settings["PATH_FAMILIES"]
    all_families = build_families(max(90, (count + 1) // 2 - len(FAMILIES) // 2))
    for label in (0, 1):
        families = [(i, p) for i, (p, y) in enumerate(all_families) if y == label]
        families = families[:(count + label) // 2]
        rng.shuffle(families)
        a = int(len(families) * settings["TRAIN_SPLIT"])
        b = a + int(len(families) * settings["VALIDATION_SPLIT"])
        for split, subset in zip(groups, (families[:a], families[a:b], families[b:])):
            for family, template in subset:
                for _ in range(settings["EXAMPLES_PER_FAMILY"]):
                    if cancel is not None and cancel.is_set():
                        return None
                    relative = template.format(id=f"{rng.getrandbits(48):012x}")
                    text = content_for(label, relative.endswith((".csv", ".tsv", ".xlsx")))
                    if relative.endswith(".tsv"):
                        text = text.replace(",", "\t")
                    if relative.endswith(".json"):
                        text = json.dumps({"notes": text.rstrip()}) + "\n"
                    target = config.DATA_DIRECTORY / "corpus" / split / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_name(f".{uuid4().hex}{target.suffix}")
                    try:
                        write_sample(temporary, text)
                        temporary.replace(target)
                    finally:
                        temporary.unlink(missing_ok=True)
                    size = int(size_rng.lognormvariate(8.5, 2.0))
                    groups[split].append(dict(path=relative, label=label, family=family, size=size))
    config.DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    manifest = dict(groups, configuration=settings,
                    family_names={i: path for i, (path, _) in enumerate(all_families)})
    target = config.DATA_DIRECTORY / "dataset.json"
    temporary = target.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    if include_demo:
        generate_demo()
    print("Generated synthetic dataset:", {k: len(v) for k, v in groups.items()})
    return groups


if __name__ == "__main__":
    generate()
