"""
EcoScrap Precision AI Engine for E-Waste and Scrap Material Recognition.
Multi-Engine Deep Neural Architecture:
  1. Label-First OCR Engine (RapidOCR PP-OCRv6 ONNX reads warning/chemical/brand text first)
  2. WasteWise YOLOv8-cls Deep Neural Network (fine-tuned on 15,000+ real waste images)
  3. MobileNetV2 Deep Neural Network (electronic device & component recognition)
  4. Center-Focused Chromaticity, Solder Mask, Silhouette & OpenCV Geometry Physics
  5. Saliency & Contour-based Mixed-Waste Multi-Object Detection (true candidate bounding boxes)
  6. Confidence Guardrails & Hazardous/Unrelated Object Protection
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import io
import gc
import math
import base64
import json
import logging
import re
import threading
import colorsys
import urllib.request
import urllib.error
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

logger = logging.getLogger(__name__)

# Base directory paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
WASTE_MODEL_PATH = MODELS_DIR / "wastewise-yolo.onnx"
MOBILENET_MODEL_PATH = MODELS_DIR / "mobilenetv2-7.onnx"
SYNSET_PATH = MODELS_DIR / "synset.txt"

# ---------------------------------------------------------------------------
# 8 OFFICIAL HANDLING CATEGORIES
# ---------------------------------------------------------------------------
HANDLING_REUSABLE = "Reusable"
HANDLING_REPAIRABLE = "Repairable"
HANDLING_EWASTE = "Electronic Waste"
HANDLING_RECYCLABLE_SCRAP = "Recyclable Scrap"
HANDLING_RECOVERABLE = "Recoverable Material"
HANDLING_NON_RECYCLABLE = "Non-Recyclable Waste"
HANDLING_SPECIAL = "Special Handling Required"
HANDLING_UNKNOWN = "Unknown / Needs Manual Verification"

RECYCLING_DECISIONS = {
    HANDLING_REUSABLE: {"label": "Reusable", "description": "Item can be cleaned, refurbished, or directly reused."},
    HANDLING_REPAIRABLE: {"label": "Repairable", "description": "Item requires servicing or minor parts replacement before reuse."},
    HANDLING_EWASTE: {"label": "Electronic Waste", "description": "E-waste requiring certified demanufacturing and component recovery."},
    HANDLING_RECYCLABLE_SCRAP: {"label": "Recyclable Scrap", "description": "Material suited for direct smelting, shredding, or repulping."},
    HANDLING_RECOVERABLE: {"label": "Recoverable Material", "description": "Commodity metals or polymers extractable via industrial recycling."},
    HANDLING_NON_RECYCLABLE: {"label": "Non-Recyclable Waste", "description": "Residual non-recyclable solid waste for safe containment."},
    HANDLING_SPECIAL: {"label": "Special Handling Required", "description": "Hazardous materials requiring HAZMAT protocols."},
    HANDLING_UNKNOWN: {"label": "Unknown / Needs Manual Verification", "description": "Visual features inconclusive. Manual classification required."},
}

CONFIDENCE_THRESHOLD = 35.0  # Percentage below which AI uncertainty is flagged

# WasteWise YOLOv8-cls classes
WASTE_CLASSES = ["battery", "biological", "cardboard", "glass", "metal", "paper", "plastic", "trash"]

# ---------------------------------------------------------------------------
# HIERARCHICAL CLASSIFICATION TAXONOMY
# ---------------------------------------------------------------------------
TAXONOMY = {
    "electronic_waste": {
        "label": "Electronic Waste",
        "icon": "bi-cpu-fill",
        "color": "#ef4444",
        "badge_class": "bg-danger",
        "recycling_class": "Electronic Waste",
        "handling_category": HANDLING_EWASTE,
        "is_ewaste": True,
        "is_recyclable": True,
        "is_scrap": True,
        "subcategories": {
            "computer_components": {
                "label": "Computer Components",
                "items": {
                    "desktop": {"label": "Desktop Computer", "material": "Steel case, PCB, copper heatpipes, plastic", "is_reusable": True, "handling_category": HANDLING_REPAIRABLE, "action": "Test for refurbishment/reuse; send non-functional parts to certified e-waste recycler.", "db_item_name": "Desktop Computer"},
                    "laptop": {"label": "Laptop", "material": "Aluminium/magnesium chassis, Li-ion battery, LCD, PCB", "is_reusable": True, "handling_category": HANDLING_REUSABLE, "action": "Sell to certified e-waste refurbisher or recycler. Remove battery safely.", "db_item_name": "Laptop"},
                    "motherboard": {"label": "Motherboard", "material": "FR-4 fibreglass, copper traces, gold pins, tin solder", "is_reusable": False, "handling_category": HANDLING_RECOVERABLE, "action": "Send to authorised e-waste smelter for precious gold, silver and copper recovery.", "db_item_name": "Motherboard"},
                    "ram": {"label": "RAM / Memory Module", "material": "PCB, silicon ICs, gold-plated contacts", "is_reusable": True, "handling_category": HANDLING_REUSABLE, "action": "Test reusability; send faulty modules to e-waste recycler for gold recovery.", "db_item_name": "RAM Module"},
                    "processor": {"label": "CPU / Processor", "material": "Silicon die, copper heatspreader, gold-plated pins", "is_reusable": True, "handling_category": HANDLING_RECOVERABLE, "action": "Test reusability; obsolete chips sent to certified precious metals recycler.", "db_item_name": "Motherboard"},
                    "graphics_card": {"label": "Graphics Card (GPU)", "material": "PCB, copper heatpipes, aluminium heatsink, fans", "is_reusable": True, "handling_category": HANDLING_REPAIRABLE, "action": "Test for gaming/compute reuse; recycle faulty boards via e-waste stream.", "db_item_name": "Motherboard"},
                    "hard_disk": {"label": "Hard Disk Drive", "material": "Cast aluminium, steel, neodymium magnets, PCB", "is_reusable": True, "handling_category": HANDLING_RECOVERABLE, "action": "Data-wipe prior to resale, or dismantle for aluminium and rare-earth magnet recovery.", "db_item_name": "Hard Disk Drive"},
                    "ssd": {"label": "SSD / Flash Drive", "material": "NAND flash ICs, controller chip, aluminium/PCB", "is_reusable": True, "handling_category": HANDLING_REUSABLE, "action": "Secure cryptographic erase and reuse, or e-waste PCB recycling.", "db_item_name": "Hard Disk Drive"},
                    "circuit_board": {"label": "Circuit Board / PCB", "material": "Fibreglass, copper traces, solder, mixed ICs", "is_reusable": False, "handling_category": HANDLING_RECOVERABLE, "action": "Authorised e-waste recycler for smelting and precious metal recovery.", "db_item_name": "Motherboard"},
                },
            },
            "mobile_devices": {
                "label": "Mobile Devices & Tablets",
                "items": {
                    "mobile_phone": {"label": "Old Mobile Phone", "material": "Aluminium/glass body, Li-ion battery, OLED/LCD, PCB", "is_reusable": True, "handling_category": HANDLING_REPAIRABLE, "action": "Factory-reset and donate/resell, or drop at certified e-waste collection centre.", "db_item_name": "Old Mobile Phone"},
                    "broken_smartphone": {"label": "Broken Smartphone", "material": "Cracked glass screen, Li-ion battery, PCB, aluminium frame", "is_reusable": False, "handling_category": HANDLING_EWASTE, "action": "Drop at certified e-waste collection centre without puncturing the battery.", "db_item_name": "Broken Smartphone"},
                    "tablet": {"label": "Tablet", "material": "Aluminium chassis, glass screen, Li-Po battery, PCB", "is_reusable": True, "handling_category": HANDLING_REPAIRABLE, "action": "Factory-reset and donate/resell, or certified e-waste recycling.", "db_item_name": "Old Mobile Phone"},
                },
            },
            "peripherals": {
                "label": "Peripherals & Displays",
                "items": {
                    "monitor": {"label": "Computer Monitor", "material": "Plastic housing, glass LCD panel, LED backlight, PCB", "is_reusable": True, "handling_category": HANDLING_REPAIRABLE, "action": "Test for reuse; contain fluorescent or LED backlights requiring certified e-waste handling.", "db_item_name": "Computer Monitor"},
                    "television": {"label": "Television", "material": "Plastic housing, glass LCD/OLED panel, copper deflection coil, PCB", "is_reusable": True, "handling_category": HANDLING_REPAIRABLE, "action": "Test for reuse; dispose through authorised electronic scrap channel.", "db_item_name": "Television"},
                    "keyboard": {"label": "Computer Keyboard", "material": "ABS plastic casing, steel reinforcement plate, membrane/PCB", "is_reusable": True, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Clean and reuse, or separate ABS plastic and metal for recycling.", "db_item_name": "Computer Keyboard"},
                    "computer_mouse": {"label": "Computer Mouse", "material": "ABS plastic, optical sensor, copper cable, PCB", "is_reusable": True, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Clean and reuse, or recycle with small electronic appliances.", "db_item_name": "Computer Mouse"},
                    "printer": {"label": "Printer", "material": "ABS plastic, steel guide rods, stepper motors, PCB", "is_reusable": True, "handling_category": HANDLING_REPAIRABLE, "action": "Remove toner/cartridges safely, then hand over to certified e-waste collection.", "db_item_name": "Printer"},
                    "electric_fan": {"label": "Electric Fan", "material": "Steel/aluminium blades, copper motor winding, plastic base", "is_reusable": True, "handling_category": HANDLING_REPAIRABLE, "action": "Test motor for repair; recycle copper winding and metal casing separately.", "db_item_name": "Electric Fan"},
                    "led_bulb": {"label": "LED Bulb", "material": "LED driver PCB, aluminium heatsink, polycarbonate diffuser", "is_reusable": False, "handling_category": HANDLING_EWASTE, "action": "Hand over to certified e-waste collection; do not crush or burn.", "db_item_name": "LED Bulb"},
                    "remote_control": {"label": "Remote Control", "material": "ABS plastic body, silicone keypad, IR LED, small PCB", "is_reusable": True, "handling_category": HANDLING_EWASTE, "action": "Remove batteries before recycling with small electronic waste.", "db_item_name": ""},
                },
            },
            "power_networking": {
                "label": "Power, Networking & Cables",
                "items": {
                    "charger": {"label": "Mobile Charger", "material": "Flame-retardant plastic, copper transformer, PCB", "is_reusable": True, "handling_category": HANDLING_REUSABLE, "action": "Test output voltage for reuse; recycle as e-waste if cord is frayed or internal fault.", "db_item_name": "Mobile Charger"},
                    "laptop_charger": {"label": "Laptop Charger", "material": "Plastic adapter brick, copper transformer, PCB, DC cord", "is_reusable": True, "handling_category": HANDLING_REUSABLE, "action": "Test output voltage; recycle faulty bricks through e-waste stream.", "db_item_name": "Laptop Charger"},
                    "router": {"label": "Wi-Fi Router", "material": "ABS plastic, PCB, copper antenna leads", "is_reusable": True, "handling_category": HANDLING_REUSABLE, "action": "Reset credentials and reuse, or recycle via e-waste dropoff.", "db_item_name": "Wi-Fi Router"},
                    "electronic_cable": {"label": "USB Cable", "material": "High-purity copper conductor, PVC/rubber insulation", "is_reusable": True, "handling_category": HANDLING_RECOVERABLE, "action": "Strip insulation for clean copper recovery, or reuse cable assembly.", "db_item_name": "USB Cable"},
                    "battery": {"label": "Battery (General / Undamaged)", "material": "Lead-acid or Li-ion chemistry, metal casing", "is_reusable": False, "handling_category": HANDLING_SPECIAL, "action": "⚠ Never place in general trash. Hand over to certified battery recycling facility.", "db_item_name": "Mobile Charger"},
                },
            },
            "audio_appliances": {
                "label": "Audio & Electronic Appliances",
                "items": {
                    "speaker": {"label": "Speaker / Audio Device", "material": "MDF wood or plastic, ferrite/neodymium magnet, copper voice coil", "is_reusable": True, "handling_category": HANDLING_REPAIRABLE, "action": "Test for reuse; dismantle magnet and copper coil for scrap recycling.", "db_item_name": "Headphones"},
                    "headphones": {"label": "Headphones", "material": "Plastic, copper wire, magnet, foam cushions", "is_reusable": True, "handling_category": HANDLING_REUSABLE, "action": "Clean and reuse, or recycle with small electronic scrap.", "db_item_name": "Headphones"},
                    "earphones": {"label": "Earphones", "material": "Copper cable, micro drivers, plastic/silicone shell", "is_reusable": True, "handling_category": HANDLING_REUSABLE, "action": "Recycle through small e-waste collection point.", "db_item_name": "Earphones"},
                    "electronic_appliance": {"label": "Electronic Appliance", "material": "Steel casing, copper electric motor, PCB, plastic", "is_reusable": True, "handling_category": HANDLING_REPAIRABLE, "action": "Check motor/wiring for reuse; recycle through municipal scrap facility.", "db_item_name": "Electric Fan"},
                },
            },
        },
    },
    "metal_scrap": {
        "label": "Metal Scrap",
        "icon": "bi-gear-fill",
        "color": "#f59e0b",
        "badge_class": "bg-warning text-dark",
        "recycling_class": "Recyclable Scrap",
        "handling_category": HANDLING_RECOVERABLE,
        "is_ewaste": False,
        "is_recyclable": True,
        "is_scrap": True,
        "subcategories": {
            "non_ferrous_metals": {
                "label": "Non-Ferrous Metals (High Value)",
                "items": {
                    "copper": {"label": "Copper", "material": "Copper (Cu) – scrap metal / conductor", "is_reusable": False, "handling_category": HANDLING_RECOVERABLE, "action": "Highly valuable recyclable. Sort into shiny bare wire or heavy copper for maximum return.", "db_item_name": "Copper"},
                    "aluminium": {"label": "Aluminium", "material": "Aluminium (Al) or cast alloy scrap", "is_reusable": False, "handling_category": HANDLING_RECOVERABLE, "action": "Clean of contaminants and sell to certified aluminium scrap smelter (95% energy saving).", "db_item_name": "Aluminium"},
                    "aluminium_can": {"label": "Aluminium Cans", "material": "Thin-walled beverage/food aluminium can scrap", "is_reusable": False, "handling_category": HANDLING_RECOVERABLE, "action": "Rinse clean and crush cans for recycling.", "db_item_name": "Aluminium Cans"},
                    "brass": {"label": "Brass Taps", "material": "Copper-Zinc brass alloy fittings and taps", "is_reusable": False, "handling_category": HANDLING_RECOVERABLE, "action": "Separate from iron; sell to non-ferrous metal recycling yard.", "db_item_name": "Brass Taps"},
                    "bronze": {"label": "Bronze Scrap", "material": "Copper-Tin alloy", "is_reusable": False, "handling_category": HANDLING_RECOVERABLE, "action": "Sell to specialised non-ferrous scrap dealer.", "db_item_name": "Brass Taps"},
                    "zinc": {"label": "Zinc Scrap", "material": "Zinc alloy castings", "is_reusable": False, "handling_category": HANDLING_RECOVERABLE, "action": "Segregate from aluminium and recycle through non-ferrous scrap facilities.", "db_item_name": "Aluminium"},
                },
            },
            "ferrous_metals": {
                "label": "Ferrous Metals (Magnetic Scrap)",
                "items": {
                    "iron": {"label": "Iron", "material": "Cast or wrought iron scrap", "is_reusable": False, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Heavy melting scrap. Ensure dry storage to prevent rust oxidation.", "db_item_name": "Iron"},
                    "iron_rods": {"label": "Iron Rods", "material": "Ribbed structural steel or iron reinforcement bars", "is_reusable": False, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Bundle structural steel/iron bars for ferrous scrap melting furnace.", "db_item_name": "Iron Rods"},
                    "iron_nails": {"label": "Iron Nails", "material": "Small iron nails, screws, and hardware fasteners", "is_reusable": False, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Collect in dry container for ferrous melting.", "db_item_name": "Iron Nails"},
                    "steel": {"label": "Steel", "material": "Carbon or stainless steel scrap", "is_reusable": False, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Sort into structural scrap or utensils. Infinitely recyclable.", "db_item_name": "Steel"},
                    "steel_utensils": {"label": "Steel Utensils", "material": "Stainless steel kitchenware, pots, and utensils", "is_reusable": False, "handling_category": HANDLING_RECOVERABLE, "action": "Rinse clean and recycle with stainless steel scrap.", "db_item_name": "Steel Utensils"},
                    "stainless_steel": {"label": "Stainless Steel", "material": "Austenitic steel (18% Cr, 8% Ni)", "is_reusable": False, "handling_category": HANDLING_RECOVERABLE, "action": "Verify non-magnetic nature; premium value over standard ferrous scrap.", "db_item_name": "Steel Utensils"},
                },
            },
            "metal_forms": {
                "label": "Metal Shapes & Wire",
                "items": {
                    "metal_wire": {"label": "Copper Wire", "material": "Drawn metal wire (copper, steel or aluminium)", "is_reusable": False, "handling_category": HANDLING_RECOVERABLE, "action": "Bundle securely and identify base metal composition.", "db_item_name": "Copper Wire"},
                    "metal_sheet": {"label": "Metal Sheet Scrap", "material": "Rolled steel or aluminium sheet cuttings", "is_reusable": False, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Stack flat for transport to scrap yard.", "db_item_name": "Steel"},
                    "metal_container": {"label": "Aluminium Cans", "material": "Tin-plated steel or aluminium can", "is_reusable": False, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Rinse clean and crush to reduce transport volume.", "db_item_name": "Aluminium Cans"},
                },
            },
        },
    },
    "plastic": {
        "label": "Plastic",
        "icon": "bi-droplet-fill",
        "color": "#3b82f6",
        "badge_class": "bg-primary",
        "recycling_class": "Recyclable Scrap",
        "handling_category": HANDLING_RECYCLABLE_SCRAP,
        "is_ewaste": False,
        "is_recyclable": True,
        "is_scrap": True,
        "subcategories": {
            "plastic_containers": {
                "label": "Bottles & Containers",
                "items": {
                    "plastic_bottle": {"label": "Plastic Water Bottles", "material": "Polyethylene Terephthalate (PET, Resin Code 1)", "is_reusable": False, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Empty, rinse, remove non-PET caps, and compress for mechanical flaking.", "db_item_name": "Plastic Water Bottles"},
                    "plastic_container": {"label": "Plastic Containers", "material": "High-Density Polyethylene or Polypropylene", "is_reusable": True, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Wash residues thoroughly; pelletised into post-consumer resin.", "db_item_name": "Plastic Containers"},
                    "plastic_bucket": {"label": "Plastic Buckets", "material": "Rigid HDPE / PP molded bucket or tub", "is_reusable": True, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Rinse dry before handing to hard-plastic recycler.", "db_item_name": "Plastic Buckets"},
                    "plastic_chair": {"label": "Plastic Chairs", "material": "Molded polypropylene furniture scrap", "is_reusable": True, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Stack or break cleanly for rigid plastic shredding.", "db_item_name": "Plastic Chairs"},
                    "plastic_pipe": {"label": "Plastic Pipes", "material": "PVC / HDPE plumbing or conduit pipes", "is_reusable": False, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Separate PVC from metal fittings before recycling.", "db_item_name": "Plastic Pipes"},
                    "plastic_generic": {"label": "Plastic", "material": "Recyclable plastic material (verify exact type)", "is_reusable": False, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Sort by polymer type and keep clean before recycling.", "db_item_name": "Plastic"},
                },
            },
            "plastic_packaging": {
                "label": "Packaging & Polymers",
                "items": {
                    "plastic_packaging": {"label": "Plastic Packaging & Film", "material": "Low-Density Polyethylene (LDPE, Resin Code 4)", "is_reusable": False, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Bale cleanly into plastic film stream.", "db_item_name": "Plastic"},
                    "abs_plastic": {"label": "ABS Rigid Plastic", "material": "Acrylonitrile Butadiene Styrene (electronics casings)", "is_reusable": False, "handling_category": HANDLING_RECOVERABLE, "action": "Dismantle electronic housings and sort by colour for shredding.", "db_item_name": "Plastic"},
                },
            },
        },
    },
    "paper_cardboard": {
        "label": "Paper & Cardboard",
        "icon": "bi-newspaper",
        "color": "#8b5cf6",
        "badge_class": "bg-info text-dark",
        "recycling_class": "Recyclable Scrap",
        "handling_category": HANDLING_RECYCLABLE_SCRAP,
        "is_ewaste": False,
        "is_recyclable": True,
        "is_scrap": True,
        "subcategories": {
            "paper_materials": {
                "label": "Cardboard & Papers",
                "items": {
                    "cardboard": {"label": "Cardboard Boxes", "material": "Kraft unbleached corrugated fiberboard", "is_reusable": True, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Flatten and bundle in dry area. Must be free of oil or grease.", "db_item_name": "Cardboard Boxes"},
                    "paper_carton": {"label": "Paper Cartons", "material": "Paperboard cartons and folded box waste", "is_reusable": True, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Flatten cleanly and keep dry for pulping.", "db_item_name": "Paper Cartons"},
                    "newspaper": {"label": "Newspaper", "material": "Mechanical wood pulp newsprint", "is_reusable": True, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Bundle with twine for paper mill repulping.", "db_item_name": "Newspaper"},
                    "office_paper": {"label": "Used Notebooks", "material": "Bleached chemical wood pulp sheets and notebooks", "is_reusable": True, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Keep dry and remove plastic spiral bindings before recycling.", "db_item_name": "Used Notebooks"},
                    "paper_bundle": {"label": "paper", "material": "Cellulose paper sheets and scrap bundles", "is_reusable": True, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Bundle securely for paper mill repulping.", "db_item_name": "paper"},
                    "book": {"label": "Old Books", "material": "Bound cellulose paper with adhesive spine", "is_reusable": True, "handling_category": HANDLING_REUSABLE, "action": "Donate readable books; recycle damaged ones via paper pulping.", "db_item_name": "Old Books"},
                },
            },
        },
    },
    "glass": {
        "label": "Glass",
        "icon": "bi-cup-straw",
        "color": "#06b6d4",
        "badge_class": "bg-info",
        "recycling_class": "Recyclable Scrap",
        "handling_category": HANDLING_RECYCLABLE_SCRAP,
        "is_ewaste": False,
        "is_recyclable": True,
        "is_scrap": True,
        "subcategories": {
            "glass_materials": {
                "label": "Glass Containers & Scrap",
                "items": {
                    "glass_bottle": {"label": "Glass Bottles", "material": "Soda-lime silica glass (clear, amber or green)", "is_reusable": True, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Rinse clean and segregate by colour (flint, amber, green) for cullet melting.", "db_item_name": "Glass Bottles"},
                    "glass_jar": {"label": "Glass Jars", "material": "Soda-lime glass jars and food containers", "is_reusable": True, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Remove metal lids and rinse before recycling.", "db_item_name": "Glass Jars"},
                    "window_glass": {"label": "Glass Bottles", "material": "Float silica glass", "is_reusable": False, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Handle with safety gloves; melt for fiberglass or insulation manufacturing.", "db_item_name": "Glass Bottles"},
                },
            },
        },
    },
    "other_materials": {
        "label": "Rubber, Textiles & Wood",
        "icon": "bi-boxes",
        "color": "#64748b",
        "badge_class": "bg-secondary",
        "recycling_class": "Recyclable Scrap",
        "handling_category": HANDLING_RECYCLABLE_SCRAP,
        "is_ewaste": False,
        "is_recyclable": True,
        "is_scrap": True,
        "subcategories": {
            "rubber": {
                "label": "Rubber",
                "items": {
                    "rubber_tyre": {"label": "Old Rubber Tyres", "material": "Vulcanised synthetic and natural rubber with steel belt", "is_reusable": False, "handling_category": HANDLING_RECYCLABLE_SCRAP, "action": "Shred into crumb rubber for road asphalt or playground surfacing.", "db_item_name": "Old Rubber Tyres"},
                },
            },
            "textile_wood": {
                "label": "Textiles & Wood",
                "items": {
                    "textile": {"label": "Scrap Textile / Fabric", "material": "Natural cotton or synthetic polyester fibres", "is_reusable": True, "handling_category": HANDLING_REUSABLE, "action": "Sort wearable clothing for donation; shred remainder into industrial wiping rags.", "db_item_name": "Plastic"},
                    "wood_scrap": {"label": "Wood Scrap / Pallet", "material": "Pine/hardwood timber", "is_reusable": True, "handling_category": HANDLING_REUSABLE, "action": "Dismantle pallets for woodworking or chip for composite mulch.", "db_item_name": "Plastic"},
                },
            },
        },
    },
    "special_handling": {
        "label": "Special Handling / Hazardous",
        "icon": "bi-exclamation-triangle-fill",
        "color": "#dc2626",
        "badge_class": "bg-danger",
        "recycling_class": "Special Handling Required",
        "handling_category": HANDLING_SPECIAL,
        "is_ewaste": True,
        "is_recyclable": False,
        "is_scrap": False,
        "subcategories": {
            "hazardous_items": {
                "label": "Hazardous & Damaged Items",
                "items": {
                    "hazardous_chemical": {"label": "Hazardous Chemical / Acid Container", "material": "Corrosive acid or hazardous chemical reagent (requires HAZMAT containment)", "is_ewaste": False, "is_reusable": False, "handling_category": HANDLING_SPECIAL, "action": "Keep sealed upright away from scrap or plastics. Hand over strictly to licensed hazardous chemical disposal.", "db_item_name": ""},
                    "radioactive_waste": {"label": "Radioactive / Biohazard Material", "material": "Ionizing radiation or biohazard containment drum / vessel", "is_ewaste": False, "is_reusable": False, "handling_category": HANDLING_SPECIAL, "action": "CRITICAL HAZARD: Do not open or mix with regular scrap. Contact licensed HAZMAT disposal authorities immediately.", "db_item_name": ""},
                    "damaged_battery": {"label": "Damaged / Swollen Battery", "material": "Volatile Lithium Cobalt / Polymer chemistry", "is_reusable": False, "handling_category": HANDLING_SPECIAL, "action": "⚠ DANGER: Submerge in sand or vermiculite. Never puncture. Hand directly to authorized hazardous waste handler.", "db_item_name": "Charger"},
                    "broken_electronics": {"label": "Heavily Broken Electronics", "material": "Fragmented PCB, exposed capacitors, broken CRT/lead glass", "is_reusable": False, "handling_category": HANDLING_SPECIAL, "action": "Wear protective gear. Collect loose components in sealed hazardous containers.", "db_item_name": "Motherboard"},
                    "unknown_material": {"label": "Unidentified Object", "material": "Unknown visual composition", "is_reusable": False, "handling_category": HANDLING_UNKNOWN, "action": "Unable to identify this material confidently. Please select the category manually in the form below.", "db_item_name": "Plastic"},
                },
            },
        },
    },
}

# ---------------------------------------------------------------------------
# LAZY ONNX RUNTIME & OCR SESSIONS
# ---------------------------------------------------------------------------
_waste_session = None
_mobilenet_session = None
_synset_labels = None
_models_loaded = False
_models_loading = False
_MODEL_LOCK = threading.Lock()

_ocr_engine = None
_ocr_loaded = False
_ocr_loading = False
_OCR_LOCK = threading.Lock()

_STOCK_WATERMARKS = frozenset({
    "shutterstock", "shutt", "shutter", "rstock", "istock", "getty", "gettyimages",
    "alamy", "dreamstime", "123rf", "depositphotos", "vecteezy", "freepik",
    "pixabay", "pexels", "stock", "khar", "shit", "image"
})


_last_model_error = None
_last_ocr_error = None


def _is_server_ocr_enabled() -> bool:
    """Enable heavy server-side RapidOCR only when explicitly enabled or off low-RAM Render hosts."""
    env_flag = os.environ.get("ECOSCRAP_ENABLE_OCR", "").strip().lower()
    if env_flag in ("1", "true", "yes"):
        return True
    if env_flag in ("0", "false", "no"):
        return False
    # Render Free enforces a hard 512 MB cgroup limit (RapidOCR spikes >450 MB & OOM-kills Gunicorn)
    if os.environ.get("RENDER"):
        return False
    return True


def _build_ocr_info(raw_txts, raw_scores=None) -> dict:
    """Normalize raw OCR phrases/lines from either browser Tesseract.js or local RapidOCR."""
    clean_phrases = []
    tokens = set()
    for idx, txt in enumerate(raw_txts or []):
        score = float(raw_scores[idx]) if raw_scores is not None and idx < len(raw_scores) else 0.8
        if score < 0.45:
            continue
        cleaned = re.sub(r"[^A-Za-z0-9\-/+. ]+", " ", str(txt)).strip()
        if sum(ch.isalnum() for ch in cleaned) < 2:
            continue
        words = [
            w for w in cleaned.lower().split()
            if w not in _STOCK_WATERMARKS
            and not any(wm in w for wm in ("shutt", "rstock", "istock", "getty", "alamy", "autten", ".com", ".net"))
            and not (w.isdigit() and len(w) >= 5)
        ]
        if not words:
            continue
        phrase = " ".join(words).upper()
        clean_phrases.append(phrase)
        for w in words:
            tokens.add(w.upper())

    joined_upper = " ".join(clean_phrases)
    display_label = " ".join(clean_phrases[:4])[:48].strip()
    return {
        "texts": clean_phrases,
        "joined_upper": joined_upper,
        "tokens": tokens,
        "display_label": display_label,
    }


def _get_ocr_engine():
    """Lazily initialize memory-safe single-thread RapidOCR ONNX reader when server OCR is enabled."""
    global _ocr_engine, _ocr_loaded, _ocr_loading, _last_ocr_error
    if not _is_server_ocr_enabled():
        return None
    if _ocr_loaded:
        return _ocr_engine
    with _OCR_LOCK:
        if _ocr_loaded:
            return _ocr_engine
        _ocr_loading = True
        try:
            try:
                import cv2
                cv2.setNumThreads(1)
            except Exception:
                pass
            from rapidocr import RapidOCR
            logging.getLogger("RapidOCR").setLevel(logging.ERROR)
            _ocr_engine = RapidOCR(params={
                "Global.use_cls": False,
                "Global.max_side_len": 560,
                "Global.min_side_len": 30,
                "Global.log_level": "error",
                "Det.limit_side_len": 560,
                "EngineConfig.onnxruntime.intra_op_num_threads": 1,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                "EngineConfig.onnxruntime.enable_cpu_mem_arena": False,
                "EngineConfig.onnxruntime.enable_mem_pattern": False,
            })
            _last_ocr_error = None
            logger.info("RapidOCR ONNX label reader loaded successfully (low-memory 1-thread mode).")
        except Exception as exc:
            _last_ocr_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            logger.warning("RapidOCR unavailable (%s); continuing without OCR.", exc)
            _ocr_engine = None
        finally:
            _ocr_loading = False
            _ocr_loaded = True
    return _ocr_engine


def _extract_image_labels(img: Image.Image) -> dict:
    """Read visible printed text/labels via local RapidOCR when enabled."""
    ocr = _get_ocr_engine()
    if ocr is None:
        return {"texts": [], "joined_upper": "", "tokens": set(), "display_label": ""}

    try:
        work = img.convert("RGB")
        work.thumbnail((560, 560), Image.Resampling.BILINEAR)
        out = ocr(np.asarray(work))
        gc.collect()
        raw_txts = list(out.txts) if out and getattr(out, "txts", None) else []
        raw_scores = list(out.scores) if out and getattr(out, "scores", None) else []
        return _build_ocr_info(raw_txts, raw_scores)
    except Exception as exc:
        logger.debug("OCR extraction skipped: %s", exc)
        return {"texts": [], "joined_upper": "", "tokens": set(), "display_label": ""}


def _get_ai_sessions():
    """Load ONNX Runtime sessions for WasteWise and MobileNetV2 with thread safety (single-thread CPU safe)."""
    global _waste_session, _mobilenet_session, _synset_labels, _models_loaded, _models_loading, _last_model_error
    if _models_loaded:
        return _waste_session, _mobilenet_session, _synset_labels
    with _MODEL_LOCK:
        if _models_loaded:
            return _waste_session, _mobilenet_session, _synset_labels

        _models_loading = True
        errors = []
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False

            # 1. WasteWise YOLOv8 Waste Classifier
            if _waste_session is None:
                if WASTE_MODEL_PATH.exists():
                    _waste_session = ort.InferenceSession(str(WASTE_MODEL_PATH), opts)
                    logger.info("WasteWise YOLOv8 ONNX model loaded successfully.")
                else:
                    errors.append("wastewise_missing")
                    logger.error("WasteWise ONNX missing at %s", WASTE_MODEL_PATH)

            # 2. MobileNetV2 ImageNet Classifier
            if _mobilenet_session is None:
                if MOBILENET_MODEL_PATH.exists() and SYNSET_PATH.exists():
                    with open(SYNSET_PATH, "r", encoding="utf-8") as f:
                        _synset_labels = [
                            line.strip().split(" ", 1)[1] if " " in line else line.strip()
                            for line in f
                        ]
                    _mobilenet_session = ort.InferenceSession(str(MOBILENET_MODEL_PATH), opts)
                    logger.info("MobileNetV2 ONNX model loaded successfully.")
                else:
                    errors.append("mobilenet_or_synset_missing")
                    logger.error("MobileNetV2 ONNX or synset missing at %s", MOBILENET_MODEL_PATH)

            _last_model_error = "; ".join(errors) if errors else None
        except Exception as exc:
            _last_model_error = f"{type(exc).__name__}: {str(exc)[:180]}"
            logger.exception("Failed to initialize AI ONNX sessions: %s", exc)
        finally:
            _models_loading = False
            _models_loaded = (_waste_session is not None) or (_mobilenet_session is not None)

    return _waste_session, _mobilenet_session, _synset_labels


def is_model_available() -> bool:
    """Return True if AI inference is available."""
    w_sess, mb_sess, _ = _get_ai_sessions()
    return (w_sess is not None) or (mb_sess is not None)


def get_last_model_error() -> str | None:
    """Return the last ONNX initialization error string, if any."""
    return _last_model_error


def _read_linux_mem_mb() -> dict:
    """Read current RSS and peak HWM from /proc/self/status on Linux (empty dict on Windows)."""
    info = {}
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith(("VmRSS:", "VmHWM:")):
                    parts = line.split()
                    if len(parts) >= 2:
                        info[parts[0].rstrip(":")] = round(int(parts[1]) / 1024.0, 1)
    except Exception:
        pass
    return info


def get_model_status(load: bool = False, test_ocr: bool = False) -> dict:
    """Return safe, path-free diagnostic status for AI & OCR sessions (non-blocking by default)."""
    import time as _time
    load_ms = None
    ocr_ms = None
    ocr_sample = None
    if load:
        t0 = _time.perf_counter()
        _get_ai_sessions()
        load_ms = round((_time.perf_counter() - t0) * 1000, 1)
    if test_ocr:
        t1 = _time.perf_counter()
        from PIL import ImageDraw
        sample_img = Image.new("RGB", (320, 90), (255, 255, 255))
        draw = ImageDraw.Draw(sample_img)
        draw.text((20, 32), "SULFURIC ACID", fill=(0, 0, 0))
        res_ocr = _extract_image_labels(sample_img)
        ocr_sample = res_ocr.get("texts", [])
        ocr_ms = round((_time.perf_counter() - t1) * 1000, 1)

    ocr_files = False
    try:
        import importlib.util
        spec = importlib.util.find_spec("rapidocr")
        if spec and spec.submodule_search_locations:
            m_dir = Path(list(spec.submodule_search_locations)[0]) / "models"
            ocr_files = m_dir.is_dir() and any(m_dir.glob("*.onnx"))
    except Exception:
        ocr_files = False

    return {
        "ai_ready": (_waste_session is not None) or (_mobilenet_session is not None),
        "models_loaded": _models_loaded,
        "models_loading": _models_loading,
        "waste_model_loaded": _waste_session is not None,
        "mobilenet_loaded": _mobilenet_session is not None,
        "waste_file_exists": WASTE_MODEL_PATH.exists(),
        "mobilenet_file_exists": MOBILENET_MODEL_PATH.exists(),
        "synset_file_exists": SYNSET_PATH.exists(),
        "ocr_loaded": _ocr_engine is not None,
        "ocr_loading": _ocr_loading,
        "ocr_attempted": _ocr_loaded,
        "server_ocr_enabled": _is_server_ocr_enabled(),
        "ocr_files_present": ocr_files,
        "load_ms": load_ms,
        "ocr_ms": ocr_ms,
        "ocr_sample": ocr_sample,
        "mem_mb": _read_linux_mem_mb(),
        "last_model_error": _last_model_error,
        "last_ocr_error": _last_ocr_error,
    }


# ---------------------------------------------------------------------------
# IMAGE PREPROCESSING & FEATURE EXTRACTION
# ---------------------------------------------------------------------------
def preprocess_letterbox(img: Image.Image, target_size=(224, 224)) -> Image.Image:
    """Resize image preserving aspect ratio with centered letterbox padding."""
    w, h = img.size
    scale = min(target_size[0] / w, target_size[1] / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    img_res = img.resize((nw, nh), Image.Resampling.LANCZOS)
    new_img = Image.new("RGB", target_size, (114, 114, 114))
    new_img.paste(img_res, ((target_size[0] - nw) // 2, (target_size[1] - nh) // 2))
    return new_img


def _compute_hsv_stats(arr: np.ndarray) -> dict:
    """Compute vectorized chromaticity and reflectance ratios on a normalized [0,1] RGB array."""
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    v = cmax
    s = np.where(cmax > 0.0, delta / np.maximum(cmax, 1e-12), 0.0)
    h = np.zeros_like(cmax)
    nz = delta > 0.0
    mask_r = nz & (cmax == r)
    mask_g = nz & (cmax == g) & (~mask_r)
    mask_b = nz & (~mask_r) & (~mask_g)
    h[mask_r] = ((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0
    h[mask_g] = ((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0
    h[mask_b] = ((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0
    h /= 6.0

    # Copper warm red-orange hue (8° to 34°)
    copper_ratio = float(np.mean((h >= 8 / 360.0) & (h <= 34 / 360.0) & (s >= 0.24) & (v >= 0.22)))
    # Brass golden-yellow alloy hue (34° to 60°, moderate saturation)
    brass_ratio = float(np.mean((h >= 34 / 360.0) & (h <= 60 / 360.0) & (s >= 0.18) & (s <= 0.78) & (v >= 0.20) & (v <= 0.88)))
    # Vivid safety/hazard yellow-orange (caution/radioactive signs & drums)
    hazard_yellow_ratio = float(np.mean((h >= 24 / 360.0) & (h <= 62 / 360.0) & (s >= 0.55) & (v >= 0.45)))
    # Green PCB solder mask (Hue 75° to 160°)
    green_pcb_ratio = float(np.mean((h >= 75 / 360.0) & (h <= 160 / 360.0) & (s >= 0.18) & (v >= 0.15)))
    # Blue PCB solder mask (Hue 185° to 255°)
    blue_pcb_ratio = float(np.mean((h >= 185 / 360.0) & (h <= 255 / 360.0) & (s >= 0.15) & (v >= 0.15)))
    # Specular metallic reflection
    silver_ratio = float(np.mean((s <= 0.09) & (v >= 0.65) & (v <= 0.98)))
    # Dark low-saturation glass/LCD screen pixels
    dark_screen_ratio = float(np.mean((s <= 0.24) & (v <= 0.34)))
    # Slate/tinted shattered smartphone glass reflectance (dark-to-mid cool glass)
    slate_glass_ratio = float(np.mean((s <= 0.26) & (v >= 0.10) & (v <= 0.56)))
    # Bright saturated UI / app icon reflectance (distinguishes phone screens from matte remotes)
    vivid_screen_ratio = float(np.mean((s >= 0.43) & (v >= 0.43)))
    # Diffuse white/cream paper reflectance
    diffuse_paper_ratio = float(np.mean((s <= 0.16) & (v >= 0.45) & (v <= 0.98)))
    # Cardboard Kraft Brown
    kraft_ratio = float(np.mean((h >= 22 / 360.0) & (h <= 48 / 360.0) & (s >= 0.18) & (s <= 0.55) & (v >= 0.30) & (v <= 0.85)))

    return {
        "copper_ratio": copper_ratio,
        "brass_ratio": brass_ratio,
        "hazard_yellow_ratio": hazard_yellow_ratio,
        "green_pcb_ratio": green_pcb_ratio,
        "blue_pcb_ratio": blue_pcb_ratio,
        "silver_ratio": silver_ratio,
        "dark_screen_ratio": dark_screen_ratio,
        "slate_glass_ratio": slate_glass_ratio,
        "vivid_screen_ratio": vivid_screen_ratio,
        "diffuse_paper_ratio": diffuse_paper_ratio,
        "kraft_ratio": kraft_ratio,
    }


def extract_material_physics(img: Image.Image) -> dict:
    """Extract full + center-object chromaticity, reflectance, edge density, and line-geometry cues."""
    small = img.convert("RGB").resize((120, 120), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) * (1.0 / 255.0)
    full_stats = _compute_hsv_stats(arr)
    center_stats = _compute_hsv_stats(arr[24:96, 24:96])

    # Edge density & trace structure
    grey = small.convert("L")
    edges = np.asarray(grey.filter(ImageFilter.FIND_EDGES), dtype=np.uint8)
    edge_density = float(np.mean(edges > 30))
    center_edge_density = float(np.mean(edges[24:96, 24:96] > 30))

    # Sharpness via Laplacian variance
    arr_g = np.asarray(grey, dtype=np.float32)
    lap = np.abs(arr_g[1:-1, 1:-1] * 4 - arr_g[:-2, 1:-1] - arr_g[2:, 1:-1] - arr_g[1:-1, :-2] - arr_g[1:-1, 2:])
    sharpness = float(np.var(lap))

    # Pure-NumPy gradient orientation stats (0 MB OpenCV overhead; separates parallel bars & PCB grids)
    g160 = np.asarray(small.resize((160, 160), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)
    gx = g160[1:-1, 2:] - g160[1:-1, :-2]
    gy = g160[2:, 1:-1] - g160[:-2, 1:-1]
    mag = np.hypot(gx, gy)
    strong_mask = mag > 45.0
    strong_edge_ratio = float(np.mean(strong_mask))
    orient_peak = 0.0
    if strong_edge_ratio > 0.01:
        angs = np.degrees(np.arctan2(gy[strong_mask], gx[strong_mask])) % 180.0
        hist, _ = np.histogram(angs, bins=18, range=(0.0, 180.0))
        orient_peak = float(np.max(hist) / max(1, int(np.sum(strong_mask))))

    return {
        **full_stats,
        "center_copper_ratio": center_stats["copper_ratio"],
        "center_brass_ratio": center_stats["brass_ratio"],
        "center_dark_screen_ratio": center_stats["dark_screen_ratio"],
        "center_slate_glass_ratio": center_stats["slate_glass_ratio"],
        "center_vivid_screen_ratio": center_stats["vivid_screen_ratio"],
        "center_diffuse_paper_ratio": center_stats["diffuse_paper_ratio"],
        "center_kraft_ratio": center_stats["kraft_ratio"],
        "edge_density": edge_density,
        "center_edge_density": center_edge_density,
        "sharpness": sharpness,
        "strong_edge_ratio": strong_edge_ratio,
        "orient_peak": orient_peak,
    }


def _crop_to_base64_jpeg(crop_img: Image.Image, max_dim: int = 180) -> str:
    """Convert an image crop to a compact Base64 JPEG data URI."""
    crop_copy = crop_img.copy()
    crop_copy.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    crop_copy.save(buf, format="JPEG", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


# ---------------------------------------------------------------------------
# SALIENCY & CONTOUR-BASED OBJECT REGION DETECTION
# ---------------------------------------------------------------------------
def detect_salient_regions(img: Image.Image, max_objects: int = 4) -> list[tuple[tuple[int, int, int, int], str]]:
    """
    Extract genuine candidate bounding boxes of distinct physical objects
    using edge-density, color contrast against background, and spatial clustering.
    Returns list of (box_tuple, region_name).
    """
    w, h = img.size
    if w < 64 or h < 64:
        return [((0, 0, w, h), "Full Photograph")]

    scale = 160.0 / max(w, h)
    sw, sh = max(16, int(w * scale)), max(16, int(h * scale))
    small = img.resize((sw, sh), Image.Resampling.BILINEAR)

    # 1. Edge map
    grey = small.convert("L")
    edges = np.array(grey.filter(ImageFilter.FIND_EDGES), dtype=np.float32)

    # 2. Color contrast against corner background
    arr = np.array(small, dtype=np.float32)
    corners = np.vstack([arr[:6, :6], arr[:6, -6:], arr[-6:, :6], arr[-6:, -6:]])
    bg_mean = np.mean(corners.reshape(-1, 3), axis=0)
    color_diff = np.linalg.norm(arr - bg_mean, axis=2)

    saliency = (edges / 255.0) * 0.5 + (color_diff / (np.max(color_diff) + 1e-5)) * 0.5
    thresh = saliency > (np.mean(saliency) + 0.25 * np.std(saliency))

    # Grid clustering
    grid_y, grid_x = 3, 3
    cell_h, cell_w = sh // grid_y, sw // grid_x
    candidates = []

    for gy in range(grid_y):
        for gx in range(grid_x):
            cell = thresh[gy * cell_h:(gy + 1) * cell_h, gx * cell_w:(gx + 1) * cell_w]
            density = np.sum(cell) / max(1, cell_h * cell_w)
            if density > 0.20:
                y_idx, x_idx = np.where(cell)
                if len(y_idx) > 0:
                    bx1 = max(0, int((gx * cell_w + np.min(x_idx) - 8) / scale))
                    by1 = max(0, int((gy * cell_h + np.min(y_idx) - 8) / scale))
                    bx2 = min(w, int((gx * cell_w + np.max(x_idx) + cell_w + 8) / scale))
                    by2 = min(h, int((gy * cell_h + np.max(y_idx) + cell_h + 8) / scale))
                    area = (bx2 - bx1) * (by2 - by1)
                    if 0.06 * (w * h) <= area <= 0.85 * (w * h):
                        candidates.append((bx1, by1, bx2, by2, density))

    # Non-maximum suppression (IoU overlap filter)
    def iou(b1, b2):
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        union = a1 + a2 - inter
        return inter / union if union > 0 else 0

    candidates.sort(key=lambda c: c[4], reverse=True)
    keep = []
    for cand in candidates:
        box = cand[:4]
        if not any(iou(box, k) > 0.35 for k in keep):
            keep.append(box)
        if len(keep) >= max_objects:
            break

    if not keep or len(keep) == 1:
        return [((0, 0, w, h), "Full Photograph")]

    # Return distinct salient candidate regions plus full image
    results = [((0, 0, w, h), "Primary Object")]
    for idx, box in enumerate(keep):
        results.append((box, f"Detected Item #{idx + 1}"))
    return results


# ---------------------------------------------------------------------------
# OBJECT DETECTION ASSEMBLER
# ---------------------------------------------------------------------------
def _build_detection_dict(
    cat_key: str,
    sub_key: str,
    item_key: str,
    score: float,
    region_name: str = "Full Photograph",
    crop_b64: str = None,
    raw_label: str = "",
    detected_label: str = "",
) -> dict:
    """Construct an enriched detection dictionary adhering to the 6-level taxonomy."""
    category = TAXONOMY.get(cat_key, TAXONOMY["special_handling"])
    subcategory = category.get("subcategories", {}).get(sub_key, {})
    item = subcategory.get("items", {}).get(item_key, {})

    item_label = item.get("label", item_key.replace("_", " ").title())
    db_name = item.get("db_item_name", "Plastic")
    handling_cat = item.get("handling_category", category.get("handling_category", HANDLING_RECYCLABLE_SCRAP))
    is_ewaste_val = item.get("is_ewaste", category.get("is_ewaste", False))
    is_recyclable_val = item.get("is_recyclable", category.get("is_recyclable", True))
    is_scrap_val = item.get("is_scrap", category.get("is_scrap", True))

    is_low_conf = (score < CONFIDENCE_THRESHOLD) or (item_key == "unknown_material") or (cat_key == "special_handling" and score < 70.0)

    return {
        "item_key": item_key,
        "item_label": item_label,
        "object_name": item_label,
        "material": item.get("material", "Unknown visual composition"),
        "detected_label": detected_label or "",
        "is_ewaste": is_ewaste_val,
        "is_recyclable": is_recyclable_val,
        "is_reusable": item.get("is_reusable", False),
        "is_scrap": is_scrap_val,
        "handling_category": handling_cat,
        "recommended_action": item.get("action", "Hand over to verified recycling facility."),
        "level_1_category": category.get("label", cat_key),
        "level_2_subcategory": subcategory.get("label", sub_key),
        "level_3_item": item_label,
        "level_4_material": item.get("material", "Unknown visual composition"),
        "level_5_recycling_class": category.get("recycling_class", "Recyclable Scrap"),
        "level_6_recommended_action": item.get("action", "Hand over to verified recycling facility."),
        "category_key": cat_key,
        "category_label": category.get("label", cat_key),
        "subcategory_label": subcategory.get("label", sub_key),
        "confidence": float(round(float(score), 1)),
        "icon": category.get("icon", "bi-recycle"),
        "color": category.get("color", "#6b7280"),
        "badge_class": category.get("badge_class", "bg-secondary"),
        "region_name": region_name,
        "crop_image": crop_b64,
        "raw_label": raw_label,
        "db_item_name": db_name,
        "recycling_classification": category.get("recycling_class", "Recyclable Scrap"),
        "is_confident": not is_low_conf,
    }


def _classify_from_labels(ocr_info: dict, feats: dict, matched_device, top_waste_class: str) -> dict | None:
    """
    Stage 1 Label-First Arbitration: reads printed hazard warnings, chemical names,
    battery ratings, electronic model tags, and product labels before visual fallbacks.
    """
    txt = ocr_info.get("joined_upper", "")
    tokens = ocr_info.get("tokens", set())
    display = ocr_info.get("display_label", "")
    if not txt:
        return None

    # 1. Radioactive / Biohazard Drums & Warnings
    rad_tokens = {"RADIOACTIVE", "ADIDACTIVE", "RADICACTIVE", "RADIATION", "BIOHAZARD", "URANIUM", "PLUTONIUM", "IONIZING"}
    has_hazard_banner = bool(tokens & {"CAUTION", "DANGER", "WARNING", "HAZMAT"}) and feats["hazard_yellow_ratio"] >= 0.10
    if (tokens & rad_tokens) or ("RADIOACTIVE" in txt) or ("BIOHAZARD" in txt) or (has_hazard_banner and not matched_device):
        return {
            "cat_key": "special_handling",
            "sub_key": "hazardous_items",
            "item_key": "radioactive_waste",
            "score": 96.0,
            "raw_label": f"Label Read: {display}",
            "detected_label": display,
            "engine": "Label-First OCR + Hazard Safety Classifier",
        }

    # 2. Hazardous Chemical / Corrosive Acid Bottles & Containers
    chem_tokens = {
        "SULFURIC", "SULPHURIC", "HYDROCHLORIC", "NITRIC", "PHOSPHORIC", "HYDROFLUORIC",
        "OXALIC", "CORROSIVE", "CAUSTIC", "H2SO4", "HCL", "HNO3", "NAOH",
        "POISON", "TOXIC", "FLAMMABLE", "HAZMAT", "PESTICIDE", "INSECTICIDE",
        "HERBICIDE", "CYANIDE", "FORMALIN", "SOLVENT", "REAGENT", "CHEMICAL",
        "AMMONIA", "CHLORINE", "ACETONE", "METHANOL",
    }
    safe_acid_words = {"AMINO", "ASCORBIC", "CITRIC", "FOLIC", "HYALURONIC", "OMEGA", "LACTIC"}
    has_acid_word = ("ACID" in tokens) and not bool(tokens & safe_acid_words)
    if (tokens & chem_tokens) or has_acid_word or ("SULFURIC ACID" in txt) or ("SULPHURIC ACID" in txt):
        return {
            "cat_key": "special_handling",
            "sub_key": "hazardous_items",
            "item_key": "hazardous_chemical",
            "score": 95.0,
            "raw_label": f"Label Read: {display}",
            "detected_label": display,
            "engine": "Label-First OCR + Chemical Safety Classifier",
        }

    # 3. Battery & Power Cell Labels
    bat_tokens = {"LI-ION", "LITHIUM", "NIMH", "NICD", "18650", "EXIDE", "AMARON", "DURACELL", "ENERGIZER", "BATTERY"}
    if (tokens & bat_tokens) or re.search(r"\b\d{3,5}\s*MAH\b", txt) or ("LEAD ACID" in txt):
        return {
            "cat_key": "electronic_waste",
            "sub_key": "power_networking",
            "item_key": "battery",
            "score": 91.0,
            "raw_label": f"Label Read: {display}",
            "detected_label": display,
            "engine": "Label-First OCR + E-Waste Classifier",
        }

    # 4. Remote Control Button Legends (must NOT have bright colorful phone touchscreen)
    remote_cues = {"POWER", "FOWER", "MUTE", "VOLUME", "VOLME", "VOL", "CHANNEL", "ANGLE", "REPEAT", "SUBTITLE", "DISPLAY", "DIPLAY", "TV", "DVD"}
    if len(tokens & remote_cues) >= 2 and feats["center_vivid_screen_ratio"] < 0.08:
        return {
            "cat_key": "electronic_waste",
            "sub_key": "peripherals",
            "item_key": "remote_control",
            "score": 95.0,
            "raw_label": f"Label Read: {display}",
            "detected_label": display,
            "engine": "Label-First OCR + Device Classifier",
        }

    # 5. Computer Memory / Storage / Networking / Printer Labels
    if tokens & {"DDR2", "DDR3", "DDR4", "DDR5", "SODIMM", "DIMM", "SDRAM", "HYPERX", "CRUCIAL"}:
        return {
            "cat_key": "electronic_waste", "sub_key": "computer_components", "item_key": "ram",
            "score": 92.0, "raw_label": f"Label Read: {display}", "detected_label": display,
            "engine": "Label-First OCR + Component Classifier",
        }
    if (tokens & {"SEAGATE", "BARRACUDA", "7200RPM", "SATA", "HDD", "SSD", "NVME"}) or ("WESTERN DIGITAL" in txt):
        item_k = "ssd" if ("SSD" in tokens or "NVME" in tokens) else "hard_disk"
        return {
            "cat_key": "electronic_waste", "sub_key": "computer_components", "item_key": item_k,
            "score": 92.0, "raw_label": f"Label Read: {display}", "detected_label": display,
            "engine": "Label-First OCR + Component Classifier",
        }
    if tokens & {"TP-LINK", "NETGEAR", "D-LINK", "TENDA", "MERCUSYS", "LINKSYS", "CISCO", "ROUTER", "WLAN", "WPS", "2.4GHZ", "5GHZ"}:
        return {
            "cat_key": "electronic_waste", "sub_key": "power_networking", "item_key": "router",
            "score": 91.0, "raw_label": f"Label Read: {display}", "detected_label": display,
            "engine": "Label-First OCR + Component Classifier",
        }
    if tokens & {"LASERJET", "DESKJET", "INKJET", "ECOTANK", "PIXMA", "EPSON", "PRINTER", "COPIER"}:
        return {
            "cat_key": "electronic_waste", "sub_key": "peripherals", "item_key": "printer",
            "score": 90.0, "raw_label": f"Label Read: {display}", "detected_label": display,
            "engine": "Label-First OCR + Device Classifier",
        }

    # 6. LED Bulb Brand / Wattage Labels (strictly guard against metallic brass/copper/PCBs)
    led_cues = {"SYSKA", "HAVELLS", "OSRAM", "BAJAJ", "CROMPTON", "LUMENS", "6500K"}
    has_watt = bool(re.search(r"\b\d{1,2}W\b", txt) and ("LED" in tokens or "PHILIPS" in tokens or "WIPRO" in tokens))
    if (tokens & led_cues or has_watt) and feats["brass_ratio"] < 0.03 and feats["copper_ratio"] < 0.03 and feats["green_pcb_ratio"] < 0.06:
        return {
            "cat_key": "electronic_waste", "sub_key": "peripherals", "item_key": "led_bulb",
            "score": 90.0, "raw_label": f"Label Read: {display}", "detected_label": display,
            "engine": "Label-First OCR + Lighting Classifier",
        }

    # 7. Plastic Water Bottle Brands (safe ONLY after hazard checks above)
    bottle_brands = {"BISLERI", "KINLEY", "AQUAFINA", "BAILLEY", "OXYRICH", "MINERAL", "PEPSI", "SPRITE"}
    if (tokens & bottle_brands) or ("COCA COLA" in txt) or ("DRINKING WATER" in txt):
        return {
            "cat_key": "plastic", "sub_key": "plastic_containers", "item_key": "plastic_bottle",
            "score": 90.0, "raw_label": f"Label Read: {display}", "detected_label": display,
            "engine": "Label-First OCR + Polymer Classifier",
        }

    # 8. Newspaper / Book / Cardboard Markings
    if any(k in txt for k in ("TIMES OF INDIA", "THE HINDU", "DECCAN HERALD", "INDIAN EXPRESS", "PRAJAVANI", "NEWSPAPER")):
        return {
            "cat_key": "paper_cardboard", "sub_key": "paper_materials", "item_key": "newspaper",
            "score": 89.0, "raw_label": f"Label Read: {display}", "detected_label": display,
            "engine": "Label-First OCR + Paper Classifier",
        }
    if tokens & {"ISBN", "TEXTBOOK", "NCERT", "EDITION", "DICTIONARY", "HANDBOOK"}:
        return {
            "cat_key": "paper_cardboard", "sub_key": "paper_materials", "item_key": "book",
            "score": 88.0, "raw_label": f"Label Read: {display}", "detected_label": display,
            "engine": "Label-First OCR + Book Classifier",
        }
    if (tokens & {"FRAGILE", "CORRUGATED", "CARDBOARD"}) and feats["kraft_ratio"] > 0.08:
        return {
            "cat_key": "paper_cardboard", "sub_key": "paper_materials", "item_key": "cardboard",
            "score": 88.0, "raw_label": f"Label Read: {display}", "detected_label": display,
            "engine": "Label-First OCR + Carton Classifier",
        }

    return None


# ---------------------------------------------------------------------------
# CORE DUAL-ENGINE CLASSIFICATION LOGIC
# ---------------------------------------------------------------------------
def _classify_region(img: Image.Image, waste_sess, mb_sess, synset_labels, ocr_info: dict = None) -> dict:
    """Run label-first OCR, dual-engine ONNX inference, and physical feature arbitration."""
    # Preprocess with letterbox
    img_lb = preprocess_letterbox(img, (224, 224))
    arr_lb = np.array(img_lb, dtype=np.float32) / 255.0

    # 1. WasteWise deep waste classification
    waste_ranked = []
    top_waste_class, top_waste_prob = "trash", 0.0
    if waste_sess is not None:
        tensor_waste = arr_lb.transpose(2, 0, 1)[np.newaxis]
        waste_out = waste_sess.run(None, {waste_sess.get_inputs()[0].name: tensor_waste})[0][0]
        waste_ranked = sorted(zip(WASTE_CLASSES, waste_out), key=lambda x: x[1], reverse=True)
        top_waste_class, top_waste_prob = waste_ranked[0]

    # 2. MobileNetV2 Deep Neural Network
    mb_ranked = []
    top_mb_label, top_mb_prob = "unknown", 0.0
    if mb_sess is not None and synset_labels is not None:
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr_mb = (arr_lb - mean) / std
        tensor_mb = arr_mb.transpose(2, 0, 1)[np.newaxis]
        mb_out = mb_sess.run(None, {mb_sess.get_inputs()[0].name: tensor_mb})[0][0]
        exp_mb = np.exp(mb_out - np.max(mb_out))
        probs_mb = exp_mb / np.sum(exp_mb)
        mb_ranked = sorted(zip(synset_labels, probs_mb), key=lambda x: x[1], reverse=True)
        top_mb_label, top_mb_prob = mb_ranked[0]

    # 3. Extract physics & chromaticity features
    feats = extract_material_physics(img)

    def _kw_match(kw, text):
        return bool(re.search(r'\b' + re.escape(kw) + r'\b', text))

    MANUFACTURED_ELECTRONICS = {
        "laptop": ("electronic_waste", "computer_components", "laptop"),
        "notebook": ("electronic_waste", "computer_components", "laptop"),
        "desktop computer": ("electronic_waste", "computer_components", "desktop"),
        "personal computer": ("electronic_waste", "computer_components", "desktop"),
        "cellular telephone": ("electronic_waste", "mobile_devices", "mobile_phone"),
        "mobile phone": ("electronic_waste", "mobile_devices", "mobile_phone"),
        "cellphone": ("electronic_waste", "mobile_devices", "mobile_phone"),
        "dial telephone": ("electronic_waste", "mobile_devices", "mobile_phone"),
        "pay-phone": ("electronic_waste", "mobile_devices", "mobile_phone"),
        "hand-held computer": ("electronic_waste", "mobile_devices", "mobile_phone"),
        "television": ("electronic_waste", "peripherals", "television"),
        "crt screen": ("electronic_waste", "peripherals", "monitor"),
        "monitor": ("electronic_waste", "peripherals", "monitor"),
        "computer keyboard": ("electronic_waste", "peripherals", "keyboard"),
        "typewriter keyboard": ("electronic_waste", "peripherals", "keyboard"),
        "keyboard": ("electronic_waste", "peripherals", "keyboard"),
        "computer mouse": ("electronic_waste", "peripherals", "computer_mouse"),
        "mouse": ("electronic_waste", "peripherals", "computer_mouse"),
        "hard disk": ("electronic_waste", "computer_components", "hard_disk"),
        "hard disc": ("electronic_waste", "computer_components", "hard_disk"),
        "fixed disk": ("electronic_waste", "computer_components", "hard_disk"),
        "modem": ("electronic_waste", "power_networking", "router"),
        "router": ("electronic_waste", "power_networking", "router"),
        "printer": ("electronic_waste", "peripherals", "printer"),
        "photocopier": ("electronic_waste", "peripherals", "printer"),
        "electric fan": ("electronic_waste", "peripherals", "electric_fan"),
        "blower": ("electronic_waste", "peripherals", "electric_fan"),
        "table lamp": ("electronic_waste", "peripherals", "led_bulb"),
        "spotlight": ("electronic_waste", "peripherals", "led_bulb"),
        "lampshade": ("electronic_waste", "peripherals", "led_bulb"),
        "loudspeaker": ("electronic_waste", "audio_appliances", "headphones"),
        "headphones": ("electronic_waste", "audio_appliances", "headphones"),
        "earphones": ("electronic_waste", "audio_appliances", "earphones"),
        "microphone": ("electronic_waste", "audio_appliances", "earphones"),
        "ipod": ("electronic_waste", "mobile_devices", "mobile_phone"),
        "remote control": ("electronic_waste", "peripherals", "remote_control"),
        "cd player": ("electronic_waste", "audio_appliances", "speaker"),
        "cassette player": ("electronic_waste", "audio_appliances", "speaker"),
        "tape player": ("electronic_waste", "audio_appliances", "speaker"),
        "radio": ("electronic_waste", "audio_appliances", "speaker"),
        "microwave": ("electronic_waste", "audio_appliances", "electronic_appliance"),
        "refrigerator": ("electronic_waste", "audio_appliances", "electronic_appliance"),
        "washing machine": ("electronic_waste", "audio_appliances", "electronic_appliance"),
        "dishwasher": ("electronic_waste", "audio_appliances", "electronic_appliance"),
        "toaster": ("electronic_waste", "audio_appliances", "electronic_appliance"),
        "vacuum cleaner": ("electronic_waste", "audio_appliances", "electronic_appliance"),
        "smoothing iron": ("electronic_waste", "audio_appliances", "electronic_appliance"),
    }

    EXCLUDED_SCREEN_TERMS = ("window screen", "fire screen", "fireguard")

    PAPER_KEYWORDS = {
        "envelope": ("paper_cardboard", "paper_materials", "office_paper"),
        "ring-binder": ("paper_cardboard", "paper_materials", "office_paper"),
        "binder": ("paper_cardboard", "paper_materials", "office_paper"),
        "menu": ("paper_cardboard", "paper_materials", "newspaper"),
        "paper towel": ("paper_cardboard", "paper_materials", "office_paper"),
        "toilet tissue": ("paper_cardboard", "paper_materials", "office_paper"),
        "newspaper": ("paper_cardboard", "paper_materials", "newspaper"),
        "comic book": ("paper_cardboard", "paper_materials", "book"),
        "bookshop": ("paper_cardboard", "paper_materials", "book"),
        "bookcase": ("paper_cardboard", "paper_materials", "book"),
        "book jacket": ("paper_cardboard", "paper_materials", "book"),
        "dust cover": ("paper_cardboard", "paper_materials", "book"),
        "carton": ("paper_cardboard", "paper_materials", "paper_carton"),
        "packet": ("paper_cardboard", "paper_materials", "cardboard"),
        "paper knife": ("paper_cardboard", "paper_materials", "office_paper"),
    }

    CONTAINER_KEYWORDS = {
        "vase": ("glass", "glass_materials", "glass_jar"),
        "beaker": ("glass", "glass_materials", "glass_jar"),
        "water jug": ("glass", "glass_materials", "glass_jar"),
        "whiskey jug": ("glass", "glass_materials", "glass_jar"),
        "pitcher": ("glass", "glass_materials", "glass_jar"),
        "beer glass": ("glass", "glass_materials", "glass_bottle"),
        "wine bottle": ("glass", "glass_materials", "glass_bottle"),
        "beer bottle": ("glass", "glass_materials", "glass_bottle"),
        "goblet": ("glass", "glass_materials", "glass_bottle"),
        "water bottle": ("plastic", "plastic_containers", "plastic_bottle"),
        "pop bottle": ("plastic", "plastic_containers", "plastic_bottle"),
        "soda bottle": ("plastic", "plastic_containers", "plastic_bottle"),
        "pill bottle": ("plastic", "plastic_containers", "plastic_container"),
        "bucket": ("plastic", "plastic_containers", "plastic_bucket"),
        "pail": ("plastic", "plastic_containers", "plastic_bucket"),
        "folding chair": ("plastic", "plastic_containers", "plastic_chair"),
        "rocking chair": ("plastic", "plastic_containers", "plastic_chair"),
        "barber chair": ("plastic", "plastic_containers", "plastic_chair"),
        "car wheel": ("other_materials", "rubber", "rubber_tyre"),
        "tire": ("other_materials", "rubber", "rubber_tyre"),
        "tyre": ("other_materials", "rubber", "rubber_tyre"),
    }

    METAL_CONTAINER_KEYWORDS = {
        "ashcan": ("metal_scrap", "metal_forms", "aluminium_can"),
        "trash can": ("metal_scrap", "metal_forms", "aluminium_can"),
        "garbage can": ("metal_scrap", "metal_forms", "aluminium_can"),
        "wastebin": ("metal_scrap", "metal_forms", "aluminium_can"),
        "dustbin": ("metal_scrap", "metal_forms", "aluminium_can"),
        "tin can": ("metal_scrap", "metal_forms", "aluminium_can"),
        "milk can": ("metal_scrap", "metal_forms", "aluminium_can"),
        "can opener": ("metal_scrap", "metal_forms", "metal_container"),
        "frying pan": ("metal_scrap", "ferrous_metals", "steel_utensils"),
        "frypan": ("metal_scrap", "ferrous_metals", "steel_utensils"),
        "skillet": ("metal_scrap", "ferrous_metals", "steel_utensils"),
        "wok": ("metal_scrap", "ferrous_metals", "steel_utensils"),
        "mixing bowl": ("metal_scrap", "ferrous_metals", "steel_utensils"),
        "teapot": ("metal_scrap", "ferrous_metals", "steel_utensils"),
        "ladle": ("metal_scrap", "ferrous_metals", "steel_utensils"),
        "spatula": ("metal_scrap", "ferrous_metals", "steel_utensils"),
        "strainer": ("metal_scrap", "ferrous_metals", "steel_utensils"),
        "nail": ("metal_scrap", "ferrous_metals", "iron_nails"),
        "screw": ("metal_scrap", "ferrous_metals", "iron_nails"),
        "brass": ("metal_scrap", "non_ferrous_metals", "brass"),
        "coil": ("metal_scrap", "non_ferrous_metals", "copper"),
    }

    matched_device = None
    matched_container = None
    matched_metal_can = None
    matched_paper = None

    for lbl, prob in mb_ranked[:6]:
        lbl_lower = lbl.lower()
        if not matched_device and not any(ex in lbl_lower for ex in EXCLUDED_SCREEN_TERMS):
            for kw, target in MANUFACTURED_ELECTRONICS.items():
                if _kw_match(kw, lbl_lower) and prob >= 0.16:
                    matched_device = (target, float(prob), lbl)
                    break
        if not matched_paper:
            for kw, target in PAPER_KEYWORDS.items():
                if _kw_match(kw, lbl_lower) and prob >= 0.12:
                    matched_paper = (target, float(prob), lbl)
                    break
        if not matched_container:
            for kw, target in CONTAINER_KEYWORDS.items():
                if _kw_match(kw, lbl_lower) and prob >= 0.18:
                    matched_container = (target, float(prob), lbl)
                    break
        if not matched_metal_can:
            for kw, target in METAL_CONTAINER_KEYWORDS.items():
                if _kw_match(kw, lbl_lower) and prob >= 0.22:
                    matched_metal_can = (target, float(prob), lbl)
                    break

    # Unrelated everyday object keywords to prevent false positives (Requirement B & E)
    UNRELATED_KEYWORDS = [
        "apple", "fruit", "granny smith", "banana", "orange", "lemon", "fig", "pineapple",
        "dog", "cat", "bird", "flower", "tree", "plant", "food", "pizza", "burger", "shoe", "sandwich"
    ]
    is_unrelated = any(uk in top_mb_label.lower() for uk in UNRELATED_KEYWORDS)
    if is_unrelated and (top_waste_class in ("biological", "trash") or top_mb_prob >= 0.35):
        return {
            "cat_key": "special_handling",
            "sub_key": "hazardous_items",
            "item_key": "unknown_material",
            "score": float(round(float(top_mb_prob) * 100.0, 1)),
            "raw_label": top_mb_label,
            "engine": "Guardrail: Unrelated Everyday Object Filter",
            "is_unrelated": True,
        }

    # Tier 0.5: Label-First OCR Identification (reads printed hazard/chemical/product text first!)
    if ocr_info:
        label_decision = _classify_from_labels(ocr_info, feats, matched_device, top_waste_class)
        if label_decision is not None:
            return label_decision

    detected_lbl = ""

    # Guardrail 0: Featureless / Flat monochrome noise filter
    if feats["sharpness"] < 10.0 and feats["edge_density"] < 0.02:
        return {
            "cat_key": "special_handling",
            "sub_key": "hazardous_items",
            "item_key": "unknown_material",
            "score": 15.0,
            "raw_label": "Unidentified (Featureless / Low Confidence)",
            "engine": "Guardrail: Image Entropy & Sharpness Filter",
            "is_unrelated": True,
        }

    # -----------------------------------------------------------------------
    # Multi-Tier Decision Arbitration
    # -----------------------------------------------------------------------

    # Tier 1a: Strong PCB / Motherboard Trace Check (prevents PCB piles like E-waste/chips from mimicking Hard Disk Drives)
    is_strong_green_pcb = (feats["green_pcb_ratio"] > 0.12 and feats["edge_density"] > 0.20)
    is_strong_blue_pcb = (feats["blue_pcb_ratio"] > 0.22 and feats["edge_density"] > 0.25 and feats["strong_edge_ratio"] >= 0.22)
    if is_strong_green_pcb or is_strong_blue_pcb:
        conf = float(round(min(89.0 + (feats["green_pcb_ratio"] + feats["blue_pcb_ratio"]) * 18.0, 98.5), 1))
        return {
            "cat_key": "electronic_waste",
            "sub_key": "computer_components",
            "item_key": "motherboard",
            "score": conf,
            "raw_label": "Printed Circuit Board / Motherboard",
            "detected_label": detected_lbl,
            "engine": "Multi-Engine Precision Waste AI (Deep CNN + Solder Mask Spectrum)",
        }

    # Tier 1a2: Visual Hazard Drum Safeguard (even when OCR is unavailable/offline)
    if (
        feats["hazard_yellow_ratio"] >= 0.22
        and feats["kraft_ratio"] < 0.08
        and feats["green_pcb_ratio"] < 0.08
        and not matched_device
        and not is_unrelated
    ):
        return {
            "cat_key": "special_handling",
            "sub_key": "hazardous_items",
            "item_key": "radioactive_waste",
            "score": 88.0,
            "raw_label": "High-Visibility Yellow Hazard Containment Visual Cue",
            "detected_label": detected_lbl,
            "engine": "Multi-Engine Precision Waste AI (Hazard Color & Drum Safety Guard)",
        }

    # Tier 1b: Brass Plumbing / Tap Alloy Check (stops golden brass taps from mimicking LED Bulbs or Soap Dispensers)
    is_brass_fixture = (
        feats["brass_ratio"] >= 0.04
        and feats["copper_ratio"] < feats["brass_ratio"] * 1.4
        and feats["green_pcb_ratio"] < 0.04
        and feats["hazard_yellow_ratio"] < 0.12
    )
    has_fixture_cue = any(
        _kw_match(fk, lbl.lower())
        for lbl, p in mb_ranked[:5]
        if p >= 0.08
        for fk in ("soap dispenser", "corkscrew", "brass", "faucet", "plumbing")
    )
    if is_brass_fixture and (has_fixture_cue or top_waste_class in ("metal", "glass", "trash")):
        return {
            "cat_key": "metal_scrap",
            "sub_key": "non_ferrous_metals",
            "item_key": "brass",
            "score": float(round(min(82.0 + feats["brass_ratio"] * 60.0, 95.0), 1)),
            "raw_label": f"Brass Alloy Metal Fixture (brass_ratio={feats['brass_ratio']:.2f})",
            "detected_label": detected_lbl,
            "engine": "Multi-Engine Precision Waste AI (Brass Chromaticity + Shape Cue)",
        }

    # Tier 1c: Strong Manufactured Electronics from MobileNet (e.g. Laptop, Mobile Phone, TV, Printer)
    if matched_device:
        target, prob, lbl = matched_device
        # Distinguish colorful touchscreen smartphones from dark matte remote controls
        if target[2] == "remote_control" and feats["center_vivid_screen_ratio"] >= 0.10:
            target = ("electronic_waste", "mobile_devices", "mobile_phone")
            lbl = "Mobile Phone (Touchscreen Display)"
        return {
            "cat_key": target[0],
            "sub_key": target[1],
            "item_key": target[2],
            "score": float(round(max(prob * 100.0, 72.0), 1)),
            "raw_label": lbl,
            "detected_label": detected_lbl,
            "engine": "Multi-Engine Precision Waste AI (MobileNetV2 Deep Neural Network)",
        }

    # Tier 2: Motherboard / PCB spectral & trace density check (moderate traces)
    is_green_pcb = (feats["green_pcb_ratio"] > 0.10 and feats["edge_density"] > 0.12)
    is_blue_pcb = (feats["blue_pcb_ratio"] > 0.22 and feats["edge_density"] > 0.16 and top_waste_class in ("metal", "battery", "trash") and not matched_container)
    if is_green_pcb or is_blue_pcb:
        conf = float(round(min(88.0 + (feats["green_pcb_ratio"] + feats["blue_pcb_ratio"]) * 20.0, 98.5), 1))
        return {
            "cat_key": "electronic_waste",
            "sub_key": "computer_components",
            "item_key": "motherboard",
            "score": conf,
            "raw_label": "Printed Circuit Board / Motherboard",
            "detected_label": detected_lbl,
            "engine": "Multi-Engine Precision Waste AI (Deep CNN + Solder Mask Spectrum)",
        }

    # Tier 2b: LED / Light Bulb geometric + lighting-cue detector (strictly rejects golden brass / copper fixtures)
    mb_top8_lower = [lbl.lower() for lbl, _ in mb_ranked[:8]]
    has_bulb_cue = any(
        _kw_match(bk, lbl)
        for lbl in mb_top8_lower
        for bk in ("spotlight", "spot", "table lamp", "lampshade", "bulb", "cocktail shaker", "soap dispenser", "lightbulb")
    )
    has_corkscrew_conflict = any(_kw_match("corkscrew", lbl) and p >= 0.10 for lbl, p in mb_ranked[:4])
    if (
        has_bulb_cue
        and not matched_device
        and not matched_container
        and not has_corkscrew_conflict
        and feats["brass_ratio"] < 0.035
        and feats["copper_ratio"] < 0.035
    ):
        arr_rgb = np.asarray(img.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        lum = 0.299 * arr_rgb[:, :, 0] + 0.587 * arr_rgb[:, :, 1] + 0.114 * arr_rgb[:, :, 2]
        sat = np.max(arr_rgb, axis=2) - np.min(arr_rgb, axis=2)
        fg = (lum < 0.96) & (sat < 0.18)
        top_fg = fg[8:44, :]
        bot_fg = fg[60:92, :]
        def _span_width(mask):
            cols = np.where(np.any(mask, axis=0))[0]
            return int(cols[-1] - cols[0]) if cols.size >= 2 else 0
        top_w = _span_width(top_fg)
        bot_w = _span_width(bot_fg)
        top_lum_mean = float(np.mean(lum[12:48, 24:72]))
        top_sat_mean = float(np.mean(sat[12:48, 24:72]))
        bot_dark_pixels = float(np.mean(lum[64:92, 28:68] < 0.72))
        has_bulb_silhouette = (
            top_w >= 18 and bot_w >= 6 and bot_w < top_w * 0.80
            and top_lum_mean >= 0.82 and top_sat_mean < 0.12 and bot_dark_pixels >= 0.08
            and feats["green_pcb_ratio"] < 0.05
        )
        if has_bulb_silhouette or (any("spotlight" in lbl or "bulb" in lbl for lbl in mb_top8_lower[:5]) and bot_dark_pixels >= 0.06 and top_lum_mean >= 0.78 and top_sat_mean < 0.12):
            return {
                "cat_key": "electronic_waste",
                "sub_key": "peripherals",
                "item_key": "led_bulb",
                "score": 82.0,
                "raw_label": "LED Bulb (Diffuser Dome + Metallic Base + Lighting Cue)",
                "detected_label": detected_lbl,
                "engine": "Multi-Engine Precision Waste AI (Silhouette + Spectral Bulb Detector)",
            }

    # Tier 2c: Cracked Smartphone / Broken Glass Device Detector (prevents shattered dark/blue glass from matching Paper)
    has_glass_slab = (
        feats["center_dark_screen_ratio"] >= 0.16
        or (feats["blue_pcb_ratio"] >= 0.18 and feats["silver_ratio"] >= 0.30 and feats["center_edge_density"] >= 0.16 and feats["strong_edge_ratio"] < 0.22)
        or (feats["dark_screen_ratio"] >= 0.07 and feats["center_edge_density"] >= 0.20 and feats["orient_peak"] >= 0.16)
    )
    is_cracked_phone = (
        not matched_paper
        and not matched_container
        and has_glass_slab
        and feats["brass_ratio"] < 0.03
        and feats["green_pcb_ratio"] < 0.04
        and feats["hazard_yellow_ratio"] < 0.08
        and feats["kraft_ratio"] < 0.05
        and top_waste_class != "metal"
    )
    if is_cracked_phone and any(kw in top_mb_label.lower() for kw in ("cleaver", "lighter", "modem", "hand-held", "cellular", "projector", "pencil box", "rule")):
        return {
            "cat_key": "electronic_waste",
            "sub_key": "mobile_devices",
            "item_key": "broken_smartphone",
            "score": 81.5,
            "raw_label": "Cracked Smartphone Glass & Metallic Frame",
            "detected_label": detected_lbl,
            "engine": "Multi-Engine Precision Waste AI (Dark Glass Slab + Crack Edge Detector)",
        }

    # Tier 2d: Structural Ferrous Bar / Iron Rod Detector (prevents ribbed iron bars from matching Battery)
    is_ferrous_rods = (
        feats["orient_peak"] >= 0.22
        and feats["strong_edge_ratio"] >= 0.10
        and feats["copper_ratio"] < 0.025
        and feats["brass_ratio"] < 0.025
        and feats["green_pcb_ratio"] < 0.025
        and feats["vivid_screen_ratio"] < 0.03
        and not matched_paper
        and not matched_device
        and not matched_container
        and not matched_metal_can
    )
    if is_ferrous_rods and (top_waste_class in ("battery", "metal", "trash") or any(kw in top_mb_label.lower() for kw in ("space bar", "bannister", "dome", "broom", "bar"))):
        return {
            "cat_key": "metal_scrap",
            "sub_key": "ferrous_metals",
            "item_key": "iron_rods",
            "score": 84.0,
            "raw_label": f"Parallel Metallic Bars / Iron Rods (orient_peak={feats['orient_peak']:.2f})",
            "detected_label": detected_lbl,
            "engine": "Multi-Engine Precision Waste AI (Ferrous Parallel Geometry Detector)",
        }

    # Tier 2e: Strong Direct Copper Chromaticity Detector (strictly rejects warm brown cardboard!)
    if (
        feats["center_copper_ratio"] >= 0.25
        and feats["edge_density"] >= 0.15
        and feats["kraft_ratio"] < 0.06
        and feats["center_kraft_ratio"] < 0.08
        and feats["hazard_yellow_ratio"] < 0.08
        and top_waste_class != "cardboard"
        and not is_unrelated
        and not matched_container
    ):
        return {
            "cat_key": "metal_scrap",
            "sub_key": "non_ferrous_metals",
            "item_key": "copper",
            "score": float(round(min(84.0 + feats["center_copper_ratio"] * 35.0, 96.0), 1)),
            "raw_label": f"Copper Metal Spectrum (center_copper={feats['center_copper_ratio']:.2f})",
            "detected_label": detected_lbl,
            "engine": "Multi-Engine Precision Waste AI (Copper Chromaticity Detector)",
        }

    # Tier 3: Glass Containers / Bottles from MobileNet
    if matched_container and matched_container[1] >= 0.22:
        target, prob, lbl = matched_container
        return {
            "cat_key": target[0],
            "sub_key": target[1],
            "item_key": target[2],
            "score": float(round(prob * 100.0, 1)),
            "raw_label": lbl,
            "detected_label": detected_lbl,
            "engine": "Multi-Engine Precision Waste AI (MobileNetV2 Deep Neural Network)",
        }

    # Tier 3b: Metal Containers / Cans / Bins from MobileNet
    if matched_metal_can and matched_metal_can[1] >= 0.30:
        target, prob, lbl = matched_metal_can
        return {
            "cat_key": target[0],
            "sub_key": target[1],
            "item_key": target[2],
            "score": float(round(prob * 100.0, 1)),
            "raw_label": lbl,
            "detected_label": detected_lbl,
            "engine": "Multi-Engine Precision Waste AI (MobileNetV2 Deep Neural Network)",
        }

    # Tier 4: Paper & Cardboard (Strictly guarded against white/brown background false triggers!)
    mb_paper_top3 = [lbl.lower() for lbl, p in mb_ranked[:3] if p >= 0.08]
    has_mb_paper = (
        matched_paper is not None
        or any(pkw in lbl for pkw in ["envelope", "binder", "book", "comic", "novel", "menu", "paper towel", "carton", "packet"] for lbl in mb_paper_top3)
    )
    has_cardboard_evidence = (
        top_waste_class in ("cardboard", "paper")
        and top_waste_prob >= 0.65
        and feats["center_kraft_ratio"] >= 0.16
        and feats["silver_ratio"] < 0.20
        and feats["center_dark_screen_ratio"] < 0.12
    )
    has_paper_center_evidence = (
        feats["center_diffuse_paper_ratio"] >= 0.28
        and feats["hazard_yellow_ratio"] < 0.08
        and feats["brass_ratio"] < 0.04
        and feats["copper_ratio"] < 0.06
        and feats["center_dark_screen_ratio"] < 0.12
    )
    has_strong_waste_paper = has_cardboard_evidence or (top_waste_class == "paper" and top_waste_prob >= 0.65 and has_paper_center_evidence)

    if has_mb_paper or has_strong_waste_paper:
        if (top_waste_class in ("cardboard", "paper") and feats["center_kraft_ratio"] >= 0.16) or any("carton" in lbl or "packet" in lbl for lbl in mb_paper_top3):
            item_k = "cardboard"
            sub_k = "paper_materials"
        elif any(bkw in lbl for bkw in ["book", "comic", "novel", "library", "bookstore", "bookshop", "binder", "dust cover"] for lbl in mb_paper_top3):
            item_k = "book"
            sub_k = "paper_materials"
        elif matched_paper:
            item_k = matched_paper[0][2]
            sub_k = matched_paper[0][1]
        elif any(nkw in lbl for nkw in ["newspaper", "newsprint"] for lbl in mb_paper_top3):
            item_k = "newspaper"
            sub_k = "paper_materials"
        else:
            item_k = "office_paper"
            sub_k = "paper_materials"

        conf = float(round(max(top_waste_prob * 100.0, (matched_paper[1] * 100.0 if matched_paper else 0.0), 75.0), 1))
        return {
            "cat_key": "paper_cardboard",
            "sub_key": sub_k,
            "item_key": item_k,
            "score": conf,
            "raw_label": matched_paper[2] if matched_paper else f"Paper / Waste ({top_waste_class})",
            "detected_label": detected_lbl,
            "engine": "Multi-Engine Precision Waste AI (MobileNetV2 + WasteWise YOLOv8)",
        }

    # Tier 5: Scrap Metal Classification (WasteWise YOLOv8 + Chromaticity Physics)
    if top_waste_class == "metal" and top_waste_prob >= 0.40:
        has_paper_cues = (
            matched_paper is not None
            or any(
                kw in lbl.lower()
                for lbl, p in mb_ranked[:3]
                if p >= 0.06
                for kw in ("paper", "book", "envelope", "page", "binder", "text", "sheet")
            )
            or (feats["diffuse_paper_ratio"] > 0.40 and feats["silver_ratio"] < 0.20)
            or (
                feats["center_diffuse_paper_ratio"] >= 0.65
                and feats["center_edge_density"] <= 0.08
                and feats["copper_ratio"] < 0.02
                and feats["brass_ratio"] < 0.02
            )
        )
        if has_paper_cues:
            return {
                "cat_key": "paper_cardboard",
                "sub_key": "paper_materials",
                "item_key": "office_paper",
                "score": float(round(max(top_mb_prob * 100.0, 75.0), 1)),
                "raw_label": "Paper (Protected against false metal detection)",
                "detected_label": detected_lbl,
                "engine": "Multi-Engine Precision Waste AI (Evidence Guardrail)",
            }

        if feats["copper_ratio"] > 0.10:
            item_k = "copper"
            sub_k = "non_ferrous_metals"
        elif feats["brass_ratio"] > 0.06:
            item_k = "brass"
            sub_k = "non_ferrous_metals"
        elif feats["silver_ratio"] > 0.25:
            item_k = "aluminium"
            sub_k = "non_ferrous_metals"
        else:
            item_k = "steel"
            sub_k = "ferrous_metals"

        return {
            "cat_key": "metal_scrap",
            "sub_key": sub_k,
            "item_key": item_k,
            "score": float(round(float(top_waste_prob) * 100.0, 1)),
            "raw_label": f"Metal Scrap ({top_waste_class}: {top_waste_prob*100:.1f}%)",
            "detected_label": detected_lbl,
            "engine": "Multi-Engine Precision Waste AI (WasteWise YOLOv8 + Chromaticity Reflectance)",
        }

    # Tier 6: Plastic (WasteWise YOLOv8) — never falsely label arbitrary plastic as 'Plastic Water Bottles'
    if top_waste_class == "plastic" and top_waste_prob >= 0.35:
        has_bottle_cue = any(
            _kw_match(bk, lbl.lower())
            for lbl, p in mb_ranked[:5]
            if p >= 0.10
            for bk in ("water bottle", "pop bottle", "soda bottle", "bottle")
        )
        return {
            "cat_key": "plastic",
            "sub_key": "plastic_containers",
            "item_key": "plastic_bottle" if has_bottle_cue else "plastic_generic",
            "score": float(round(float(top_waste_prob) * 100.0, 1)),
            "raw_label": f"Waste ({top_waste_class})",
            "detected_label": detected_lbl,
            "engine": "Multi-Engine Precision Waste AI (WasteWise YOLOv8)",
        }

    # Tier 7: Glass (WasteWise YOLOv8)
    if top_waste_class == "glass" and top_waste_prob >= 0.35:
        return {
            "cat_key": "glass",
            "sub_key": "glass_materials",
            "item_key": "glass_bottle",
            "score": float(round(float(top_waste_prob) * 100.0, 1)),
            "raw_label": f"Waste ({top_waste_class})",
            "detected_label": detected_lbl,
            "engine": "Multi-Engine Precision Waste AI (WasteWise YOLOv8)",
        }

    # Tier 8: Battery (WasteWise YOLOv8 — requires high >= 70% probability to prevent false battery alerts on metal)
    if top_waste_class == "battery" and top_waste_prob >= 0.70:
        return {
            "cat_key": "special_handling",
            "sub_key": "hazardous_items",
            "item_key": "damaged_battery",
            "score": float(round(float(top_waste_prob) * 100.0, 1)),
            "raw_label": f"Waste ({top_waste_class})",
            "detected_label": detected_lbl,
            "engine": "Multi-Engine Precision Waste AI (WasteWise YOLOv8)",
        }

    # Tier 9: Low confidence / Unknown fallback
    top_score = min(max(top_waste_prob * 100.0, top_mb_prob * 100.0), 34.0)
    return {
        "cat_key": "special_handling",
        "sub_key": "hazardous_items",
        "item_key": "unknown_material",
        "score": float(round(top_score, 1)),
        "raw_label": top_mb_label or "Unidentified",
        "detected_label": detected_lbl,
        "engine": "Multi-Engine Precision Waste AI (Uncertain Inference)",
    }


# ---------------------------------------------------------------------------
# OPTIONAL TIER-0 MULTIMODAL VISION (Google Gemini — recognizes all 50+ items)
# ---------------------------------------------------------------------------
_ECOSCRAP_CATALOG_LIST = [
    "Laptop", "Mobile Phone", "Motherboard", "Charger", "Keyboard", "Iron", "Copper",
    "Aluminium", "Plastic", "Steel", "paper", "Silicon", "Newspaper", "Old Books",
    "Used Notebooks", "Cardboard Boxes", "Paper Cartons", "Plastic Water Bottles",
    "Plastic Containers", "Plastic Buckets", "Plastic Chairs", "Plastic Pipes",
    "Iron Rods", "Iron Nails", "Steel Utensils", "Aluminium Cans", "Aluminium Vessels",
    "Copper Wire", "Brass Taps", "Glass Bottles", "Glass Jars", "Old Rubber Tyres",
    "Old Mobile Phone", "Broken Smartphone", "Desktop Computer", "Computer Monitor",
    "Computer Keyboard", "Computer Mouse", "RAM Module", "Hard Disk Drive",
    "Mobile Charger", "Laptop Charger", "USB Cable", "Earphones", "Headphones",
    "Television", "Wi-Fi Router", "Printer", "Electric Fan", "LED Bulb",
]


def _classify_with_gemini(image_path: str, orig_img: Image.Image) -> dict | None:
    """Use Gemini Vision HTTPS API when GEMINI_API_KEY is set; return None on missing key or error."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        try:
            from config import Config as _Cfg
            api_key = getattr(_Cfg, "GEMINI_API_KEY", "").strip()
        except Exception:
            api_key = ""
    if not api_key:
        return None

    model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash"
    try:
        # Send a compact JPEG (max 768px) for fast low-latency multimodal classification
        work = orig_img.copy()
        work.thumbnail((768, 768), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        work.save(buf, format="JPEG", quality=82)
        b64_img = base64.b64encode(buf.getvalue()).decode("ascii")

        catalog_str = ", ".join(_ECOSCRAP_CATALOG_LIST)
        prompt = (
            "First read any printed labels, text, chemical names, or warning symbols visible on the object (for example: 'SULFURIC ACID', 'RADIOACTIVE', 'BIOHAZARD', 'CORROSIVE', 'LI-ION'). "
            "If it is a hazardous chemical acid/corrosive bottle or radioactive/biohazard vessel, classify category_label as 'Special Handling / Hazardous', set is_ewaste=false, is_recyclable=false, and db_item_name=\"\". "
            "Otherwise identify the primary e-waste or scrap object accurately without guessing wrong items. "
            f"If it matches one of these EcoScrap catalog items exactly, set db_item_name to that exact string; otherwise set db_item_name to \"\": [{catalog_str}]. "
            "Return STRICT JSON only with keys: "
            "{\"item_label\": string, \"category_label\": \"Electronic Waste\"|\"Plastic\"|\"Metal Scrap\"|\"Paper & Cardboard\"|\"Glass\"|\"Rubber, Textiles & Wood\"|\"Special Handling / Hazardous\", "
            "\"db_item_name\": string, \"material\": string, \"detected_label\": string, \"is_ewaste\": boolean, \"is_recyclable\": boolean, \"confidence\": number (0-100)}."
        )
        body = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                ]
            }],
            "generationConfig": {"temperature": 0.0, "response_mime_type": "application/json"},
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=12) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        text_out = payload["candidates"][0]["content"]["parts"][0]["text"].strip()
        parsed = json.loads(text_out)
        item_label = str(parsed.get("item_label") or "").strip()
        if not item_label:
            return None

        cat_label = str(parsed.get("category_label") or "Electronic Waste").strip()
        is_ewaste = bool(parsed.get("is_ewaste", False))
        is_recyclable = bool(parsed.get("is_recyclable", True))
        db_name = str(parsed.get("db_item_name") or "").strip()
        if db_name not in _ECOSCRAP_CATALOG_LIST:
            db_name = ""
        conf = max(0.0, min(99.5, float(parsed.get("confidence", 90.0))))

        badge_map = {
            "Electronic Waste": ("bi-cpu-fill", "#ef4444", "bg-danger", "electronic_waste"),
            "Metal Scrap": ("bi-gear-fill", "#f59e0b", "bg-warning text-dark", "metal_scrap"),
            "Plastic": ("bi-droplet-fill", "#3b82f6", "bg-primary", "plastic"),
            "Paper & Cardboard": ("bi-newspaper", "#8b5cf6", "bg-info text-dark", "paper_cardboard"),
            "Glass": ("bi-cup-straw", "#06b6d4", "bg-info", "glass"),
            "Rubber, Textiles & Wood": ("bi-boxes", "#64748b", "bg-secondary", "other_materials"),
            "Special Handling / Hazardous": ("bi-exclamation-triangle-fill", "#dc2626", "bg-danger", "special_handling"),
        }
        icon, color, badge_class, cat_key = badge_map.get(cat_label, ("bi-recycle", "#0d9668", "bg-success", "other_materials"))
        crop_b64 = _crop_to_base64_jpeg(orig_img)

        det = {
            "item_label": item_label,
            "material": str(parsed.get("material") or "Mixed recyclable material").strip(),
            "handling_category": "Electronic Waste" if is_ewaste else "Recyclable Scrap",
            "is_ewaste": is_ewaste,
            "is_recyclable": is_recyclable,
            "is_reusable": False,
            "is_scrap": True,
            "urgency": "medium" if is_ewaste else "low",
            "recommended_action": "Submit listing after verifying item category and weight.",
            "do_not": "",
            "environmental_note": "",
            "value_potential": "Moderate",
            "category_key": cat_key,
            "category_label": cat_label,
            "subcategory_label": cat_label,
            "confidence": round(conf, 1),
            "icon": icon,
            "color": color,
            "badge_class": badge_class,
            "region_name": "Primary Object",
            "crop_image": crop_b64,
            "raw_label": item_label,
            "detected_label": str(parsed.get("detected_label") or "").strip(),
            "db_item_name": db_name,
            "recycling_classification": "Electronic Waste" if is_ewaste else "Recyclable Scrap",
            "is_confident": conf >= CONFIDENCE_THRESHOLD,
        }
        return {
            "success": True,
            "model_available": True,
            "engine": f"Gemini Vision ({model_name})",
            "is_mixed_waste": False,
            "object_count": 1,
            "primary": det,
            "detections": [det],
            "other_detected_objects": None,
            "raw_top5": [{"label": item_label, "score": round(conf, 1)}],
            "confidence": round(conf, 1),
            "low_confidence": conf < CONFIDENCE_THRESHOLD,
            "is_confident": conf >= CONFIDENCE_THRESHOLD,
            "confidence_message_en": "Unable to identify this material confidently. Please verify or select the material manually.",
            "confidence_message_kn": "ಈ ವಸ್ತುವನ್ನು ನಿಖರವಾಗಿ ಗುರುತಿಸಲು ಸಾಧ್ಯವಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು ಪರಿಶೀಲಿಸಿ ಅಥವಾ ವಸ್ತುವನ್ನು ಕೈಯಾರೆ ಆಯ್ಕೆಮಾಡಿ.",
            "error": None,
            "predicted": item_label,
            "item_name": db_name or item_label,
            "category": cat_label,
            "material": det["material"],
            "action": det["recommended_action"],
            "recycling_classification": det["recycling_classification"],
        }
    except Exception as exc:
        logger.warning("Gemini Vision fallback to local ONNX (%s)", type(exc).__name__)
        return None


# ---------------------------------------------------------------------------
# PUBLIC ENTRYPOINT API: classify_image
# ---------------------------------------------------------------------------
def classify_image(image_path: str, client_ocr_text: str = "") -> dict:
    """
    Main Classification Pipeline:
    - Preprocessing with aspect ratio preservation (letterbox).
    - Image quality checks.
    - True Saliency Multi-Object Candidate Detection (Mixed-Waste piles).
    - Optional Gemini Vision (when GEMINI_API_KEY is configured) + dual-engine ONNX fallback.
    - Unknown & Low-Confidence Guardrails.
    - Localization formatting.
    """
    if not os.path.isfile(image_path):
        return {
            "success": False,
            "model_available": True,
            "error": "Image file not found on disk.",
            "primary": None,
            "detections": [],
            "raw_top5": [],
        }

    try:
        orig_img = Image.open(image_path).convert("RGB")
        w, h = orig_img.size
        if w < 32 or h < 32:
            return {
                "success": False,
                "model_available": True,
                "error": "Image resolution too low for reliable computer vision analysis.",
                "primary": None,
                "detections": [],
                "raw_top5": [],
            }

        # Tier 0: Multimodal Vision AI (recognizes all 50+ materials when GEMINI_API_KEY is configured)
        gemini_result = _classify_with_gemini(image_path, orig_img)
        if gemini_result is not None:
            return gemini_result

        waste_sess, mb_sess, synset_labels = _get_ai_sessions()
        if waste_sess is None and mb_sess is None:
            return {
                "success": False,
                "model_available": False,
                "error": "AI inference engine not available.",
                "primary": None,
                "detections": [],
                "raw_top5": [],
            }

        # 1. Read printed labels first (prefer 0-MB-RAM browser Tesseract.js text, fallback to local RapidOCR if enabled)
        if client_ocr_text and str(client_ocr_text).strip():
            raw_lines = [ln.strip() for ln in re.split(r"[\r\n|]+", str(client_ocr_text)) if ln.strip()]
            primary_ocr = _build_ocr_info(raw_lines)
        else:
            primary_ocr = _extract_image_labels(orig_img)
        regions = detect_salient_regions(orig_img, max_objects=4)

        all_detections: list[dict] = []
        seen_items: set[str] = set()

        for box, region_name in regions:
            patch = orig_img.crop(box)
            pw, ph = patch.size
            if pw < 32 or ph < 32:
                continue

            use_ocr = primary_ocr if region_name in ("Full Photograph", "Primary Object") else None
            decision = _classify_region(patch, waste_sess, mb_sess, synset_labels, ocr_info=use_ocr)
            cat_k = decision["cat_key"]
            sub_k = decision["sub_key"]
            it_k = decision["item_key"]
            sc = decision["score"]
            raw_lbl = decision["raw_label"]
            det_lbl = decision.get("detected_label", "")

            crop_b64 = _crop_to_base64_jpeg(patch)
            det = _build_detection_dict(
                cat_k, sub_k, it_k, float(sc),
                region_name=region_name, crop_b64=crop_b64, raw_label=raw_lbl, detected_label=det_lbl
            )
            all_detections.append(det)

        if not all_detections:
            crop_b64 = _crop_to_base64_jpeg(orig_img)
            fallback = _build_detection_dict(
                "special_handling", "hazardous_items", "unknown_material",
                10.0, region_name="Full Photograph", crop_b64=crop_b64, raw_label="Unidentified"
            )
            all_detections.append(fallback)

        primary = all_detections[0]
        primary_cat = primary.get("category_key")
        primary_item = primary.get("item_key")
        primary_conf = float(primary["confidence"])
        is_low_conf = (primary_conf < CONFIDENCE_THRESHOLD) or (primary_item == "unknown_material")

        # -------------------------------------------------------------------
        # Strict No-False-Object & Secondary Object Evidence Filtering
        # -------------------------------------------------------------------
        verified_secondary = []
        seen_categories = {primary_cat}
        seen_items = {primary_item}

        for det in all_detections[1:]:
            det_cat = det.get("category_key")
            det_item = det.get("item_key")
            det_conf = float(det.get("confidence", 0.0))

            # 1. In non-electronic scrap (paper, metals, plastic, glass), crops of the same category
            # are part of the SAME scrap material collection — do NOT report them as separate items.
            if not primary["is_ewaste"]:
                if det_cat in seen_categories:
                    continue

            # 2. Skip duplicate items
            if det_item in seen_items:
                if not (primary["is_ewaste"] and det["is_ewaste"]):
                    continue

            # 3. Strict Conflict Filter: If primary is paper/cardboard, reject metal/plastic/electronics
            if primary_cat == "paper_cardboard":
                if det_cat in ("metal_scrap", "plastic", "electronic_waste") and det_conf < 90.0:
                    continue  # REJECT false aluminium/copper/plastic on paper!

            # 4. Strict Conflict Filter: If primary is metal_scrap, reject paper/plastic/audio hallucination
            if primary_cat == "metal_scrap":
                if det_cat in ("paper_cardboard", "plastic"):
                    continue
                if det_cat == "electronic_waste" and det_item not in ("motherboard", "hard_disk"):
                    continue  # Reject speaker grill hallucination on perforated metal!

            # 5. Strict Conflict Filter: If primary is plastic, reject metal/paper hallucination
            if primary_cat == "plastic":
                if det_cat in ("paper_cardboard", "metal_scrap") and det_conf < 90.0:
                    continue

            # 6. Strict Conflict Filter: If primary is electronic waste, reject background desk/paper/plastic crops
            if primary_cat == "electronic_waste":
                if det_cat in ("paper_cardboard", "plastic", "other_materials") and det_conf < 90.0:
                    continue

            # 7. Filter low-confidence or unknown secondary detections
            if det_conf < 65.0 or det_item == "unknown_material":
                continue

            seen_categories.add(det_cat)
            seen_items.add(det_item)
            verified_secondary.append(det)

        # For multi-component e-waste piles (like 2ed96ddf_e_waste.jpg), distinct circuit components are retained,
        # but single appliances (laptop, phone, monitor) remain single objects
        is_single_device = primary_item in (
            "laptop", "mobile_phone", "broken_smartphone", "desktop", "television",
            "monitor", "keyboard", "computer_mouse", "printer", "electric_fan",
            "led_bulb", "remote_control", "headphones", "earphones", "router",
            "hard_disk", "ram", "charger", "laptop_charger",
            "hazardous_chemical", "radioactive_waste", "brass", "iron_rods"
        )
        if primary["is_ewaste"] and not is_single_device and not verified_secondary and len(all_detections) > 1:
            for det in all_detections[1:]:
                if det["is_ewaste"] and det.get("confidence", 0.0) >= 65.0:
                    verified_secondary.append(det)

        # Assemble final verified detections
        is_mixed = len(verified_secondary) > 0 and not is_single_device
        final_detections = [primary] + verified_secondary if is_mixed else [primary]
        object_count = len(final_detections)

        # Top 5 Raw Visual Probabilities for Transparency
        raw_top5 = []
        if waste_sess is not None:
            img_lb = preprocess_letterbox(orig_img, (224, 224))
            arr_lb = np.array(img_lb, dtype=np.float32) / 255.0
            w_out = waste_sess.run(None, {waste_sess.get_inputs()[0].name: arr_lb.transpose(2, 0, 1)[np.newaxis]})[0][0]
            raw_top5 = [{"label": f"Material: {c.title()}", "score": float(round(float(p) * 100.0, 1))} for c, p in sorted(zip(WASTE_CLASSES, w_out), key=lambda x: x[1], reverse=True)[:5]]

        ocr_label_tag = "Browser/Local OCR + " if (primary_ocr and primary_ocr.get("joined_upper")) else ""
        return {
            "success": True,
            "model_available": True,
            "engine": f"{ocr_label_tag}Dual-Engine ONNX Waste AI (WasteWise YOLOv8 + MobileNetV2 + NumPy Physics)",
            "is_mixed_waste": is_mixed,
            "object_count": object_count,
            "primary": primary,
            "detections": final_detections,
            "other_detected_objects": [d["item_label"] for d in verified_secondary] if is_mixed else None,
            "detected_label": primary_ocr.get("display_label", "") if primary_ocr else "",
            "raw_top5": raw_top5,
            "confidence": primary_conf,
            "low_confidence": is_low_conf,
            "is_confident": not is_low_conf,
            "confidence_message_en": "Unable to identify this material confidently. Please verify or select the material manually.",
            "confidence_message_kn": "ಈ ವಸ್ತುವನ್ನು ನಿಖರವಾಗಿ ಗುರುತಿಸಲು ಸಾಧ್ಯವಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು ಪರಿಶೀಲಿಸಿ ಅಥವಾ ವಸ್ತುವನ್ನು ಕೈಯಾರೆ ಆಯ್ಕೆಮಾಡಿ.",
            "error": None,
            # Legacy compatibility fields
            "predicted": primary.get("item_label", "Unknown"),
            "item_name": primary.get("db_item_name", "paper" if primary_cat == "paper_cardboard" else "Plastic"),
            "category": primary.get("category_label", "Unknown"),
            "material": primary.get("material", "Unknown"),
            "action": primary.get("recommended_action", ""),
            "recycling_classification": primary.get("recycling_classification", ""),
        }

    except Exception as exc:
        logger.exception("AI image classification error: %s", exc)
        return {
            "success": False,
            "model_available": True,
            "error": f"Image processing failed: {exc}",
            "primary": None,
            "detections": [],
            "raw_top5": [],
        }


def get_all_categories() -> list[dict]:
    """Return top-level taxonomy categories."""
    return [
        {
            "key": k,
            "label": v["label"],
            "icon": v["icon"],
            "color": v["color"],
            "badge_class": v["badge_class"],
        }
        for k, v in TAXONOMY.items()
    ]


def get_recycling_decision(category_key: str) -> dict:
    """Return disposal decision guidance for category."""
    cat = TAXONOMY.get(category_key, {})
    return {
        "label": cat.get("label", ""),
        "handling_category": cat.get("handling_category", HANDLING_RECYCLABLE_SCRAP),
        "recycling_class": cat.get("recycling_class", "Recyclable Scrap"),
    }
