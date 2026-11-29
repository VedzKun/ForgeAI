# ForgeAI Ship Spares Demo — Document Synthesis Prompt
# Used to generate synthetic ship spares catalogue for Demo Run 2

**Purpose**: Generate a realistic ship spares catalogue and supplier info for Demo Run 2.

**Synthesis Prompt for CSV Catalogue**:
```
Generate a CSV file with ship spare parts catalogue. Columns:
part_number, description, category, unit_price_gbp, stock_quantity, supplier, lead_time_days

Include 30 rows covering:
- Engine parts (bearings, gaskets, seals, filters)
- Navigation equipment (GPS units, radar parts, compass)
- Safety equipment (life raft components, fire extinguisher parts)
- Deck equipment (mooring ropes, fenders, cleats)
- Electrical components (fuses, relays, switches, cables)

Example rows:
ENG-001, Main engine bearing set, Engine, 450.00, 12, MarineSupply Ltd, 7
NAV-005, GPS antenna unit, Navigation, 285.00, 3, TechMarine Co, 14
SAF-012, Life raft hydrostatic release, Safety, 95.00, 20, SafetyFirst Marine, 3
```

**Synthesis Prompt for Supplier PDF**:
```
Generate a supplier terms document for MarineSupply Ltd, a ship spares supplier.
Include:
- Payment terms: Net 30 days
- Minimum order value: £150
- Delivery times: Standard 7-14 days, Express 48hr (+25% surcharge)
- Returns policy: 30 days with original packaging, no returns on electrical items
- Warranty: 12 months on mechanical parts, 6 months on electrical
- Contact: orders@marinesupply.co.uk, Tel: +44 1234 567890
- Discount schedule: 5% over £1000, 10% over £5000, 15% over £10000
```
