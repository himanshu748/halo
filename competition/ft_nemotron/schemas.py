"""Disjoint enterprise relational database schemas and deterministic trap-triggering data builders.

24 training domains and 10 held-out evaluation domains share zero table names, zero domain
identifiers, and zero entity vocabularies. Every domain DB intentionally includes:
- 1-to-many rows in BOTH child tables (triggers fan-out double-counting on naive JOINs)
- NULL foreign keys in the secondary event table (triggers SQLite NOT IN NULL trap)
- Entities with zero parent records (triggers LEFT JOIN + COALESCE / COUNT(col) traps)
- Exact metric ties (triggers DENSE_RANK vs ROW_NUMBER / tie-breaker traps)
- Non-divisible integer counts (triggers SQLite integer division traps)
- Multiple statuses on right-hand tables (triggers LEFT JOIN ON vs WHERE filter placement)
- Multi-month chronological series (triggers LAG / rolling window frame traps)
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import sqlite3


@dataclass(frozen=True)
class DomainSpec:
    domain_id: str
    split: str  # "train" or "eval"
    domain_title: str
    # Table names
    entity_table: str
    parent_table: str
    child_a_table: str
    child_b_table: str
    # Key/column names
    entity_id: str
    entity_name: str
    entity_group: str  # region / tier / department
    parent_id: str
    parent_date: str
    parent_status: str
    parent_amount: str
    child_a_id: str
    child_a_qty: str
    child_a_unit_val: str
    child_a_cat: str
    child_b_id: str
    child_b_amt: str
    child_b_reason: str
    child_b_status: str
    # Domain vocabulary
    groups: tuple[str, str, str]
    parent_statuses: tuple[str, str, str]  # (valid, cancelled, pending)
    child_a_cats: tuple[str, str, str]
    child_b_reasons: tuple[str, str, str]
    child_b_statuses: tuple[str, str]  # (confirmed, dismissed)
    entity_names: tuple[str, ...]


TRAIN_DOMAINS: tuple[DomainSpec, ...] = (
    DomainSpec(
        "ecommerce", "train", "E-Commerce Orders",
        "ec_customers", "ec_orders", "ec_order_items", "ec_refunds",
        "customer_id", "customer_name", "region",
        "order_id", "order_date", "order_status", "shipping_fee",
        "item_id", "quantity", "unit_price", "product_category",
        "refund_id", "refund_amount", "refund_reason", "refund_status",
        ("North", "South", "West"), ("completed", "cancelled", "pending"),
        ("Electronics", "Apparel", "Home"), ("damaged", "late", "wrong_item"),
        ("approved", "rejected"),
        ("Acme Retail", "Beacon Goods", "Crestline", "Delta Mart", "Evergreen Co",
         "Frontier Supply", "Granite Peak", "Harbor Direct", "Ironwood Shop", "Juniper Trading"),
    ),
    DomainSpec(
        "saas_billing", "train", "SaaS Subscription Billing",
        "saas_accounts", "saas_invoices", "saas_usage_lines", "saas_credits",
        "account_id", "company_name", "plan_tier",
        "invoice_id", "billing_date", "invoice_status", "base_fee",
        "line_id", "units_used", "unit_rate", "feature_module",
        "credit_id", "credit_amount", "credit_cause", "credit_state",
        ("Starter", "Growth", "Enterprise"), ("paid", "void", "open"),
        ("Compute", "Storage", "API"), ("outage_sla", "billing_error", "promo"),
        ("applied", "expired"),
        ("CloudNine", "DataPulse", "EchoStack", "FluxWorks", "GridLogic",
         "HyperScale", "IndexFlow", "JetStream", "KubeCraft", "LoomWare"),
    ),
    DomainSpec(
        "hospital_clinic", "train", "Hospital Outpatient Clinic",
        "hosp_patients", "hosp_visits", "hosp_lab_tests", "hosp_adjustments",
        "patient_id", "patient_code", "insurance_tier",
        "visit_id", "visit_date", "visit_status", "copay_amount",
        "test_id", "panel_count", "panel_fee", "lab_department",
        "adj_id", "waiver_amount", "waiver_reason", "waiver_status",
        ("Gold", "Silver", "Bronze"), ("finalized", "noshow", "scheduled"),
        ("Hematology", "Radiology", "Microbiology"), ("charity", "coding_fix", "duplicate"),
        ("posted", "denied"),
        ("PT-101", "PT-102", "PT-103", "PT-104", "PT-105",
         "PT-106", "PT-107", "PT-108", "PT-109", "PT-110"),
    ),
    DomainSpec(
        "warehouse_logistics", "train", "Warehouse Freight Logistics",
        "wh_hubs", "wh_shipments", "wh_pallets", "wh_damage_claims",
        "hub_id", "hub_name", "zone",
        "shipment_id", "dispatch_date", "shipment_status", "fuel_surcharge",
        "pallet_id", "box_count", "handling_cost", "cargo_class",
        "claim_id", "claim_payout", "damage_type", "claim_status",
        ("East", "Midwest", "Pacific"), ("delivered", "aborted", "in_transit"),
        ("ColdChain", "DryGoods", "Hazmat"), ("crushed", "thawed", "missing"),
        ("settled", "disputed"),
        ("Hub-Alpha", "Hub-Bravo", "Hub-Cedar", "Hub-Dover", "Hub-Elgin",
         "Hub-Fargo", "Hub-Grove", "Hub-Haven", "Hub-Indy", "Hub-Joliet"),
    ),
    DomainSpec(
        "hr_payroll", "train", "Corporate HR Payroll",
        "hr_employees", "hr_payruns", "hr_overtime_logs", "hr_deductions",
        "emp_id", "emp_name", "department",
        "payrun_id", "pay_date", "run_status", "base_stipend",
        "log_id", "hours_logged", "hourly_rate", "shift_type",
        "deduction_id", "deduction_amt", "deduction_code", "deduction_state",
        ("Engineering", "Sales", "Operations"), ("settled", "reversed", "draft"),
        ("Weekend", "Night", "Holiday"), ("tax_adj", "advance_repay", "garnish"),
        ("enforced", "waived"),
        ("Elena Cruz", "Marcus Vance", "Priya Nair", "Owen Brooks", "Sora Sato",
         "Liam Ortiz", "Nadia Kemp", "Victor Cho", "Hannah Park", "Devon Cole"),
    ),
    DomainSpec(
        "fintech_ledger", "train", "Fintech Payment Ledger",
        "fin_merchants", "fin_batches", "fin_transactions", "fin_chargebacks",
        "merchant_id", "merchant_name", "risk_band",
        "batch_id", "settle_date", "batch_status", "gateway_fee",
        "txn_id", "item_units", "ticket_size", "card_network",
        "cb_id", "cb_amount", "cb_reason", "cb_state",
        ("Low", "Medium", "High"), ("settled", "failed", "pending"),
        ("Visa", "Mastercard", "Amex"), ("fraud", "non_delivery", "unrecognized"),
        ("upheld", "won_back"),
        ("PayMint", "SwiftCart", "NovaBistro", "VoltBike", "ClearLens",
         "OakCoffee", "PixelPrint", "RapidFix", "TrueCraft", "UrbanLeaf"),
    ),
    DomainSpec(
        "airline_ops", "train", "Commercial Airline Operations",
        "air_routes", "air_flights", "air_seat_bookings", "air_vouchers",
        "route_id", "route_code", "corridor",
        "flight_id", "flight_date", "flight_status", "landing_fee",
        "booking_id", "bags_checked", "fare_price", "cabin_class",
        "voucher_id", "voucher_value", "issue_reason", "voucher_status",
        ("Domestic", "Transatlantic", "Transpacific"), ("landed", "cancelled", "boarding"),
        ("Economy", "Premium", "Business"), ("delay", "overbooked", "baggage_loss"),
        ("redeemed", "voided"),
        ("SFO-JFK", "LAX-ORD", "SEA-BOS", "DFW-MIA", "DEN-ATL",
         "JFK-LHR", "SFO-NRT", "ORD-FRA", "LAX-SYD", "BOS-DUB"),
    ),
    DomainSpec(
        "energy_grid", "train", "Regional Power Grid",
        "grid_substations", "grid_intervals", "grid_meter_loads", "grid_penalties",
        "substation_id", "substation_name", "grid_sector",
        "interval_id", "reading_date", "interval_status", "transmission_fee",
        "load_id", "block_hours", "mwh_price", "tariff_tier",
        "penalty_id", "penalty_cost", "event_cause", "penalty_status",
        ("NorthGrid", "CentralGrid", "CoastGrid"), ("verified", "corrupted", "provisional"),
        ("Peak", "Shoulder", "OffPeak"), ("voltage_sag", "frequency_drift", "outage"),
        ("billed", "excused"),
        ("Sub-Pine", "Sub-Ridge", "Sub-Valley", "Sub-Creek", "Sub-Mesa",
         "Sub-Bluff", "Sub-Delta", "Sub-Summit", "Sub-Canyon", "Sub-Basin"),
    ),
    DomainSpec(
        "university_registrar", "train", "University Tuition & Grants",
        "uni_students", "uni_terms", "uni_course_fees", "uni_scholarships",
        "student_id", "student_name", "college",
        "term_id", "term_date", "enrollment_status", "campus_fee",
        "fee_id", "credit_hours", "per_credit_cost", "course_level",
        "award_id", "award_amount", "award_type", "award_status",
        ("Science", "Humanities", "Business"), ("enrolled", "withdrawn", "waitlisted"),
        ("Intro", "Upper", "Graduate"), ("merit", "need_based", "athletic"),
        ("disbursed", "revoked"),
        ("Aarav Sen", "Chloe Wu", "Mateo Silva", "Zoe Patel", "Noah Kim",
         "Maya Lin", "Lucas Meyer", "Amara Okafor", "Ethan Ross", "Sofia Diaz"),
    ),
    DomainSpec(
        "adtech_campaigns", "train", "AdTech Campaign Spend",
        "ad_advertisers", "ad_campaigns", "ad_placements", "ad_makegoods",
        "advertiser_id", "brand_name", "vertical",
        "campaign_id", "launch_date", "campaign_status", "platform_fee",
        "placement_id", "impressions_k", "cpm_rate", "channel_type",
        "makegood_id", "rebate_amount", "issue_type", "makegood_status",
        ("Retail", "Finance", "Travel"), ("active", "paused", "draft"),
        ("Video", "Display", "Native"), ("invalid_traffic", "underdelivery", "brand_safety"),
        ("credited", "rejected"),
        ("Lumina", "Veloce", "Aurelia", "Kinetix", "Solstice",
         "Veridian", "Nexora", "Boreal", "Cadenza", "Zephyr"),
    ),
    DomainSpec(
        "streaming_media", "train", "Creator Streaming Payouts",
        "vid_creators", "vid_releases", "vid_ad_slots", "vid_clawbacks",
        "creator_id", "channel_handle", "partner_tier",
        "release_id", "publish_date", "release_status", "hosting_fee",
        "slot_id", "views_k", "rpm_rate", "ad_format",
        "clawback_id", "clawback_amt", "claim_reason", "clawback_status",
        ("Silver", "Gold", "Diamond"), ("monetized", "demonetized", "review"),
        ("PreRoll", "MidRoll", "Sponsor"), ("copyright", "bot_views", "policy"),
        ("deducted", "overturned"),
        ("@techbyte", "@cooklab", "@trailcam", "@soundcraft", "@mathviz",
         "@retroplay", "@diyforge", "@skywatch", "@codecast", "@booknook"),
    ),
    DomainSpec(
        "ride_hailing", "train", "Urban Ride-Hailing Fleet",
        "ride_drivers", "ride_shifts", "ride_trips", "ride_adjustments",
        "driver_id", "driver_name", "city_zone",
        "shift_id", "shift_date", "shift_status", "dispatch_fee",
        "trip_id", "distance_km", "rate_per_km", "service_tier",
        "adj_id", "adj_amount", "adj_reason", "adj_status",
        ("Downtown", "Airport", "Suburbs"), ("completed", "cancelled", "active"),
        ("Standard", "Comfort", "XL"), ("route_detour", "clean_fee", "toll_dispute"),
        ("approved", "denied"),
        ("Samir Ali", "Grace Cho", "Carlos Ruiz", "Tessa Bell", "Omar Farah",
         "Kira Novak", "Benny Tang", "Rina Shah", "Derek Moon", "Laila Haddad"),
    ),
    DomainSpec(
        "retail_pos", "train", "Brick-and-Mortar POS",
        "pos_stores", "pos_receipts", "pos_scans", "pos_returns",
        "store_id", "store_name", "district",
        "receipt_id", "sale_date", "receipt_status", "bag_tax",
        "scan_id", "qty_sold", "shelf_price", "aisle_group",
        "return_id", "return_amt", "return_reason", "return_status",
        ("Metro", "Suburban", "Outlet"), ("rung", "voided", "held"),
        ("Grocery", "Pharmacy", "Hardware"), ("expired", "defective", "price_match"),
        ("refunded", "declined"),
        ("Store-01", "Store-02", "Store-03", "Store-04", "Store-05",
         "Store-06", "Store-07", "Store-08", "Store-09", "Store-10"),
    ),
    DomainSpec(
        "cloud_compute", "train", "Cloud GPU Cluster Billing",
        "cld_orgs", "cld_jobs", "cld_node_slices", "cld_sla_rebates",
        "org_id", "org_name", "support_level",
        "job_id", "run_date", "job_status", "egress_fee",
        "slice_id", "gpu_hours", "hourly_tariff", "accel_type",
        "rebate_id", "rebate_amt", "fault_type", "rebate_status",
        ("Basic", "Pro", "Dedicated"), ("succeeded", "aborted", "queued"),
        ("H100", "H200", "B200"), ("xid_error", "nvlink_drop", "host_reboot"),
        ("issued", "rejected"),
        ("DeepLab", "TensorCo", "SynthAI", "VectorOps", "ModelForge",
         "QuantMesh", "NeuralBay", "CoreML", "ApexCompute", "StrataAI"),
    ),
    DomainSpec(
        "gaming_economy", "train", "Multiplayer Game Store",
        "gm_guilds", "gm_seasons", "gm_bundle_sales", "gm_reversals",
        "guild_id", "guild_name", "server_realm",
        "season_id", "season_date", "season_status", "entry_fee",
        "sale_id", "pack_count", "pack_price", "item_rarity",
        "rev_id", "rev_amount", "rev_cause", "rev_status",
        ("NA-East", "EU-West", "AP-South"), ("closed", "voided", "live"),
        ("Common", "Epic", "Mythic"), ("minor_purchase", "stolen_card", "glitch"),
        ("confirmed", "rejected"),
        ("IronVanguard", "StarWeavers", "DuskRaiders", "FrostBane", "Solaris",
         "ShadowPact", "EmberGuard", "StormHeralds", "VoidWalkers", "Aegis"),
    ),
    DomainSpec(
        "restaurant_chain", "train", "Multi-Branch Restaurant Group",
        "rest_branches", "rest_checks", "rest_dishes", "rest_comps",
        "branch_id", "branch_name", "market",
        "check_id", "service_date", "check_status", "table_charge",
        "dish_id", "portions", "menu_price", "kitchen_station",
        "comp_id", "comp_amount", "comp_reason", "comp_status",
        ("Uptown", "Waterfront", "Midtown"), ("closed", "void", "open"),
        ("Grill", "Pastry", "Bar"), ("cold_food", "long_wait", "allergy_remake"),
        ("approved", "rejected"),
        ("Bistro-1", "Bistro-2", "Bistro-3", "Bistro-4", "Bistro-5",
         "Bistro-6", "Bistro-7", "Bistro-8", "Bistro-9", "Bistro-10"),
    ),
    DomainSpec(
        "supply_chain", "train", "Industrial Procurement",
        "sup_vendors", "sup_orders", "sup_deliveries", "sup_penalties",
        "vendor_id", "vendor_name", "country_band",
        "po_id", "po_date", "po_status", "customs_fee",
        "delivery_id", "lot_units", "unit_cost", "material_grade",
        "pen_id", "pen_amount", "defect_code", "pen_status",
        ("Domestic", "Nearshore", "Offshore"), ("received", "cancelled", "ordered"),
        ("GradeA", "GradeB", "Specialty"), ("late_arrival", "spec_fail", "short_qty"),
        ("enforced", "waived"),
        ("SteelWorks", "AlloyTech", "PolyMold", "OptiGlass", "CopperLine",
         "MicroFab", "ThermoSeal", "Ceramix", "AeroParts", "PrecisionX"),
    ),
    DomainSpec(
        "banking_loans", "train", "Commercial Loan Servicing",
        "bnk_borrowers", "bnk_loans", "bnk_installments", "bnk_fee_waivers",
        "borrower_id", "borrower_name", "credit_tier",
        "loan_id", "origination_date", "loan_status", "origination_fee",
        "inst_id", "months_billed", "monthly_amt", "rate_type",
        "waiver_id", "waiver_amt", "waiver_cause", "waiver_status",
        ("Prime", "NearPrime", "Subprime"), ("active", "defaulted", "pending"),
        ("Fixed", "Variable", "Hybrid"), ("hardship", "bank_error", "loyalty"),
        ("granted", "denied"),
        ("Oakwood LLC", "Summit Dental", "Riverbend Cafe", "Apex Auto", "Crest Realty",
         "Harbor Vet", "Mesa Bakery", "Pinewood Gym", "Valley Print", "Metro Florist"),
    ),
    DomainSpec(
        "ticketing_events", "train", "Live Venue Ticketing",
        "tkt_venues", "tkt_events", "tkt_seat_blocks", "tkt_refunds",
        "venue_id", "venue_name", "city_tier",
        "event_id", "event_date", "event_status", "facility_fee",
        "block_id", "seats_sold", "seat_price", "section_type",
        "refund_id", "refund_amt", "cancel_reason", "refund_status",
        ("Tier1", "Tier2", "Tier3"), ("held", "cancelled", "scheduled"),
        ("Floor", "LowerBowl", "Balcony"), ("rescheduled", "obstructed_view", "illness"),
        ("processed", "denied"),
        ("Grand Arena", "Civic Hall", "Redwood Bowl", "Starlight Dome", "Harbor Stage",
         "Metro Pavilion", "Summit Theater", "Riverfront Park", "Union Center", "Beacon Live"),
    ),
    DomainSpec(
        "fitness_clubs", "train", "Health & Fitness Clubs",
        "fit_members", "fit_billings", "fit_sessions", "fit_credits",
        "member_id", "member_name", "membership_level",
        "bill_id", "bill_date", "bill_status", "locker_fee",
        "session_id", "class_count", "class_rate", "program_type",
        "credit_id", "credit_amt", "credit_reason", "credit_status",
        ("Basic", "Plus", "VIP"), ("paid", "reversed", "due"),
        ("Pilates", "Spin", "Strength"), ("freeze_overlap", "coach_cancel", "referral"),
        ("applied", "expired"),
        ("Jordan Lee", "Avery Fox", "Morgan Ray", "Taylor Wu", "Casey Kim",
         "Riley Cruz", "Quinn Park", "Skyler Day", "Drew Lane", "Jamie Cho"),
    ),
    DomainSpec(
        "cyber_soc", "train", "Enterprise Security SOC",
        "soc_tenants", "soc_incidents", "soc_remediations", "soc_sla_credits",
        "tenant_id", "tenant_name", "compliance_band",
        "incident_id", "detected_date", "incident_status", "triage_fee",
        "rem_id", "endpoints_fixed", "unit_effort_cost", "severity_level",
        "sla_id", "credit_amt", "breach_type", "sla_status",
        ("SOC2", "HIPAA", "PCI"), ("resolved", "false_positive", "investigating"),
        ("Critical", "High", "Medium"), ("response_late", "containment_miss", "false_lockout"),
        ("approved", "rejected"),
        ("FinGuard", "MedVault", "RetailShield", "AeroNet", "GovCloud",
         "PaySafe", "BioTrust", "GridSec", "LogiLock", "EduNet"),
    ),
    DomainSpec(
        "biotech_lab", "train", "Biotech Assay Services",
        "bio_sponsors", "bio_studies", "bio_assays", "bio_reruns",
        "sponsor_id", "sponsor_name", "phase_group",
        "study_id", "study_date", "study_status", "setup_fee",
        "assay_id", "plate_count", "plate_price", "assay_method",
        "rerun_id", "discount_amt", "qc_issue", "rerun_status",
        ("Preclinical", "Phase1", "Phase2"), ("completed", "terminated", "active"),
        ("ELISA", "PCR", "MassSpec"), ("contamination", "drift", "reagent_lot"),
        ("credited", "disputed"),
        ("HelixBio", "NovaGen", "CellWave", "PeptideX", "ImmunoCore",
         "GeneSpark", "ViraLab", "ProtoMed", "SynergyRx", "CrisprWorks"),
    ),
    DomainSpec(
        "publishing", "train", "Book Publishing Royalties",
        "pub_authors", "pub_editions", "pub_print_runs", "pub_returns",
        "author_id", "author_name", "imprint",
        "edition_id", "release_date", "edition_status", "editorial_fee",
        "run_id", "copies_shipped", "wholesale_price", "binding_type",
        "ret_id", "deduction_amt", "return_cause", "ret_status",
        ("Fiction", "NonFiction", "Technical"), ("published", "pulled", "prepress"),
        ("Hardcover", "Paperback", "Ebook"), ("unsold_stock", "misprint", "damaged_spine"),
        ("settled", "contested"),
        ("Claire Vance", "Arthur Pendelton", "Mei-Ling Zhou", "Julian Ortiz", "Sienna Brooks",
         "Rohan Mehta", "Freya Lindqvist", "Gideon Moss", "Talia Cohen", "Kenji Mori"),
    ),
    DomainSpec(
        "fleet_maintenance", "train", "Commercial Fleet Maintenance",
        "flt_depots", "flt_workorders", "flt_parts_used", "flt_warranty_claims",
        "depot_id", "depot_name", "territory",
        "wo_id", "service_date", "wo_status", "bay_fee",
        "part_id", "part_qty", "part_price", "system_group",
        "wclaim_id", "reimburse_amt", "failure_mode", "wclaim_status",
        ("North", "Central", "South"), ("closed", "cancelled", "open"),
        ("Brakes", "Engine", "Electrical"), ("premature_wear", "recall", "install_fault"),
        ("paid", "denied"),
        ("Depot-01", "Depot-02", "Depot-03", "Depot-04", "Depot-05",
         "Depot-06", "Depot-07", "Depot-08", "Depot-09", "Depot-10"),
    ),
)

EVAL_DOMAINS: tuple[DomainSpec, ...] = (
    DomainSpec(
        "maritime_shipping", "eval", "Maritime Container Shipping",
        "mar_vessels", "mar_voyages", "mar_containers", "mar_customs_holds",
        "vessel_id", "vessel_name", "flag_region",
        "voyage_id", "sail_date", "voyage_status", "port_tariff",
        "container_id", "teu_count", "freight_rate", "cargo_category",
        "hold_id", "demurrage_fee", "hold_reason", "hold_status",
        ("Atlantic", "Pacific", "Indian"), ("arrived", "cancelled", "at_sea"),
        ("Reefer", "DryBox", "Tank"), ("manifest_gap", "xray_flag", "tariff_audit"),
        ("assessed", "waived"),
        ("MV Horizon", "MV Trident", "MV Borealis", "MV Meridian", "MV Albatross",
         "MV Zephyrus", "MV Nautilus", "MV Polaris", "MV Odyssey", "MV Solstice"),
    ),
    DomainSpec(
        "clinical_trials", "eval", "Multi-Center Clinical Trials",
        "ct_sites", "ct_cohorts", "ct_dosing_logs", "ct_protocol_deviations",
        "site_id", "site_name", "region_code",
        "cohort_id", "screen_date", "cohort_status", "site_stipend",
        "dose_id", "vial_count", "vial_cost", "arm_label",
        "dev_id", "penalty_deduction", "deviation_type", "dev_status",
        ("NA", "EU", "APAC"), ("completed", "halted", "enrolling"),
        ("Placebo", "LowDose", "HighDose"), ("window_miss", "temp_excursion", "consent_lag"),
        ("confirmed", "dismissed"),
        ("Site-Boston", "Site-Zurich", "Site-Tokyo", "Site-Toronto", "Site-Munich",
         "Site-Seoul", "Site-London", "Site-Austin", "Site-Paris", "Site-Sydney"),
    ),
    DomainSpec(
        "telecom_churn", "eval", "Telecom Carrier Billing",
        "tel_subscribers", "tel_statements", "tel_usage_blocks", "tel_disputes",
        "sub_id", "subscriber_name", "plan_segment",
        "stmt_id", "cycle_date", "stmt_status", "line_access_fee",
        "block_id", "gb_consumed", "rate_per_gb", "network_band",
        "dispute_id", "credit_issued", "dispute_reason", "dispute_status",
        ("Prepaid", "Postpaid", "Business"), ("billed", "written_off", "pending"),
        ("5G_UW", "LTE", "Roaming"), ("roaming_shock", "dropped_call", "duplicate_charge"),
        ("upheld", "rejected"),
        ("Sub-A1", "Sub-B2", "Sub-C3", "Sub-D4", "Sub-E5",
         "Sub-F6", "Sub-G7", "Sub-H8", "Sub-I9", "Sub-J10"),
    ),
    DomainSpec(
        "insurance_claims", "eval", "Property & Casualty Insurance",
        "ins_policies", "ins_claims", "ins_assessments", "ins_subrogations",
        "policy_id", "policyholder_name", "coverage_tier",
        "claim_id", "filing_date", "claim_status", "deductible_amt",
        "assess_id", "damaged_units", "unit_repair_est", "peril_type",
        "subro_id", "recovery_amt", "liability_code", "subro_status",
        ("Standard", "Preferred", "Umbrella"), ("settled", "denied", "open"),
        ("Water", "Wind", "Fire"), ("third_party", "manufacturer", "contractor"),
        ("collected", "abandoned"),
        ("Pol-1001", "Pol-1002", "Pol-1003", "Pol-1004", "Pol-1005",
         "Pol-1006", "Pol-1007", "Pol-1008", "Pol-1009", "Pol-1010"),
    ),
    DomainSpec(
        "solar_microgrid", "eval", "Solar Microgrid Generation",
        "sol_arrays", "sol_days", "sol_inverter_logs", "sol_curtailments",
        "array_id", "array_name", "climate_zone",
        "day_id", "gen_date", "day_status", "grid_sync_fee",
        "inv_id", "peak_hours", "kwh_rate", "panel_type",
        "curt_id", "lost_revenue", "curt_reason", "curt_status",
        ("Desert", "Coastal", "Highland"), ("metered", "offline", "estimated"),
        ("Mono", "Bifacial", "ThinFilm"), ("grid_congestion", "overheat", "cloud_ramp"),
        ("verified", "disputed"),
        ("Array-Helios", "Array-Sol1", "Array-SunPeak", "Array-Mesa2", "Array-Dune",
         "Array-Crest", "Array-Oasis", "Array-Dawn", "Array-Zenith", "Array-Radiant"),
    ),
    DomainSpec(
        "realestate_escrow", "eval", "Real-Estate Escrow Closings",
        "re_properties", "re_closings", "re_disbursements", "re_liens",
        "prop_id", "property_label", "metro_area",
        "closing_id", "close_date", "closing_status", "escrow_fee",
        "disb_id", "parcel_shares", "share_amount", "disb_category",
        "lien_id", "lien_holdback", "lien_type", "lien_status",
        ("BayArea", "TriState", "Sunbelt"), ("recorded", "fell_through", "pending"),
        ("Title", "Tax", "Broker"), ("hoa_arrears", "mechanic", "municipal"),
        ("enforced", "released"),
        ("Prop-Elm", "Prop-Oak", "Prop-Maple", "Prop-Birch", "Prop-Cedar",
         "Prop-Willow", "Prop-Aspen", "Prop-Spruce", "Prop-Alder", "Prop-Larch"),
    ),
    DomainSpec(
        "food_delivery", "eval", "On-Demand Food Delivery",
        "fd_couriers", "fd_deliveries", "fd_bag_items", "fd_complaints",
        "courier_id", "courier_name", "delivery_zone",
        "delivery_id", "drop_date", "delivery_status", "delivery_fee",
        "bag_item_id", "item_qty", "item_price", "cuisine_type",
        "complaint_id", "voucher_cost", "issue_code", "complaint_status",
        ("Core", "Campus", "Harbor"), ("delivered", "cancelled", "en_route"),
        ("Thai", "Pizza", "Sushi"), ("spilled", "missing_item", "cold_arrival"),
        ("refunded", "dismissed"),
        ("Alex P", "Bina R", "Caleb M", "Dana K", "Eli T",
         "Faye L", "Gabe N", "Hana S", "Ivan D", "Juno W"),
    ),
    DomainSpec(
        "manufacturing_qa", "eval", "Factory QA Batch Inspection",
        "mfg_lines", "mfg_batches", "mfg_inspections", "mfg_scrap_events",
        "line_id", "line_name", "plant_wing",
        "batch_id", "prod_date", "batch_status", "tooling_cost",
        "insp_id", "units_passed", "unit_margin", "product_spec",
        "scrap_id", "scrap_loss", "defect_type", "scrap_status",
        ("WingA", "WingB", "WingC"), ("released", "quarantined", "in_qa"),
        ("SpecX", "SpecY", "SpecZ"), ("burr", "warp", "coating_void"),
        ("confirmed", "reworked"),
        ("Line-01", "Line-02", "Line-03", "Line-04", "Line-05",
         "Line-06", "Line-07", "Line-08", "Line-09", "Line-10"),
    ),
    DomainSpec(
        "sports_league", "eval", "Pro Sports League Operations",
        "sp_teams", "sp_matches", "sp_gate_tiers", "sp_fines",
        "team_id", "team_name", "conference",
        "match_id", "match_date", "match_status", "broadcast_fee",
        "tier_id", "tickets_qty", "ticket_price", "seat_zone",
        "fine_id", "fine_amount", "infraction_code", "fine_status",
        ("EastConf", "WestConf", "NorthConf"), ("final", "postponed", "scheduled"),
        ("Courtside", "Club", "Upper"), ("delay_game", "bench_tech", "uniform_rule"),
        ("upheld", "rescinded"),
        ("Falcons", "Comets", "Titans", "Wolves", "Vipers",
         "Knights", "Ravens", "Sharks", "Pumas", "Eagles"),
    ),
    DomainSpec(
        "library_circulation", "eval", "Municipal Library Network",
        "lib_branches", "lib_cycles", "lib_acquisitions", "lib_damage_fines",
        "branch_id", "branch_name", "borough",
        "cycle_id", "cycle_date", "cycle_status", "catalog_fee",
        "acq_id", "copies_bought", "copy_cost", "media_format",
        "fine_id", "writeoff_amt", "damage_code", "fine_status",
        ("Central", "Northside", "Eastside"), ("audited", "cancelled", "open"),
        ("Print", "Audio", "Digital"), ("water_damage", "lost_copy", "torn_pages"),
        ("billed", "forgiven"),
        ("Branch-Main", "Branch-Park", "Branch-Bay", "Branch-Hill", "Branch-Oak",
         "Branch-West", "Branch-Lake", "Branch-Mill", "Branch-Gate", "Branch-Vale"),
    ),
)

ALL_DOMAINS: tuple[DomainSpec, ...] = TRAIN_DOMAINS + EVAL_DOMAINS


def build_schema_sql(d: DomainSpec) -> str:
    """Return clean SQLite CREATE TABLE DDL for a domain."""
    return f"""CREATE TABLE {d.entity_table} (
    {d.entity_id} INTEGER PRIMARY KEY,
    {d.entity_name} TEXT NOT NULL,
    {d.entity_group} TEXT NOT NULL
);

CREATE TABLE {d.parent_table} (
    {d.parent_id} INTEGER PRIMARY KEY,
    {d.entity_id} INTEGER NOT NULL REFERENCES {d.entity_table}({d.entity_id}),
    {d.parent_date} TEXT NOT NULL,
    {d.parent_status} TEXT NOT NULL,
    {d.parent_amount} REAL NOT NULL
);

CREATE TABLE {d.child_a_table} (
    {d.child_a_id} INTEGER PRIMARY KEY,
    {d.parent_id} INTEGER NOT NULL REFERENCES {d.parent_table}({d.parent_id}),
    {d.child_a_qty} INTEGER NOT NULL,
    {d.child_a_unit_val} REAL NOT NULL,
    {d.child_a_cat} TEXT NOT NULL
);

CREATE TABLE {d.child_b_table} (
    {d.child_b_id} INTEGER PRIMARY KEY,
    {d.parent_id} INTEGER REFERENCES {d.parent_table}({d.parent_id}),
    {d.child_b_amt} REAL NOT NULL,
    {d.child_b_reason} TEXT NOT NULL,
    {d.child_b_status} TEXT NOT NULL
);"""


def build_seed_sql(d: DomainSpec, seed: int) -> str:
    """Generate deterministic INSERT statements engineered to trigger all 7 SQL traps."""
    rng = random.Random(seed)
    lines: list[str] = []

    # 10 entities: indices 1..8 have parents; indices 9..10 have ZERO parents (triggers LEFT JOIN zero trap)
    for idx in range(1, 11):
        name = d.entity_names[idx - 1].replace("'", "''")
        grp = d.groups[(idx - 1) % 3]
        lines.append(
            f"INSERT INTO {d.entity_table} VALUES ({idx}, '{name}', '{grp}');"
        )

    # 28 parents across 5 months (2025-01..2025-05) for entities 1..8
    # Entity 1 & 2 get intentionally tied parent counts and amounts for ranking tie-breaker tests
    months = ("2025-01", "2025-02", "2025-03", "2025-04", "2025-05")
    valid_st, cancel_st, pend_st = d.parent_statuses
    pid = 100
    cid_a = 1000
    cid_b = 5000

    for idx in range(1, 9):
        # Entities 1 and 2 have identical valid parent counts & identical child_a totals (exact tie!)
        n_parents = 4 if idx in (1, 2, 3, 4) else 3
        for j in range(n_parents):
            pid += 1
            m = months[(idx + j) % len(months)]
            day = 5 + ((idx * 3 + j * 7) % 22)
            dt = f"{m}-{day:02d}"
            if j == n_parents - 1 and idx in (3, 5, 7):
                st = cancel_st
            elif j == n_parents - 1 and idx in (4, 6):
                st = pend_st
            else:
                st = valid_st

            if idx in (1, 2):
                p_amt = 25.00
            else:
                p_amt = round(rng.choice([15.0, 20.0, 30.0, 45.0, 50.0]), 2)

            lines.append(
                f"INSERT INTO {d.parent_table} VALUES ({pid}, {idx}, '{dt}', '{st}', {p_amt:.2f});"
            )

            # 2-3 child_a rows per parent (ensures 1-to-many fan-out!)
            n_a = 2 if idx in (1, 2) else rng.choice([2, 3])
            for k in range(n_a):
                cid_a += 1
                if idx in (1, 2):
                    qty = 2 + k
                    uval = 40.00
                    cat = d.child_a_cats[k % 3]
                else:
                    qty = rng.randint(1, 5)
                    uval = round(rng.choice([12.5, 25.0, 33.0, 47.5, 60.0, 85.0]), 2)
                    cat = d.child_a_cats[(pid + k) % 3]
                lines.append(
                    f"INSERT INTO {d.child_a_table} VALUES ({cid_a}, {pid}, {qty}, {uval:.2f}, '{cat}');"
                )

            # 0-2 child_b rows per parent (when >=2 AND child_a >=2, naive JOIN multiplies BOTH sides!)
            if idx in (1, 3, 4, 6) and j < 2:
                n_b = 2 if (idx in (1, 3) and j == 0) else 1
                for k in range(n_b):
                    cid_b += 1
                    b_amt = round(10.0 + (idx * 5.0) + (k * 7.5), 2)
                    b_reason = d.child_b_reasons[(pid + k) % 3]
                    b_st = d.child_b_statuses[0] if k == 0 else d.child_b_statuses[1]
                    lines.append(
                        f"INSERT INTO {d.child_b_table} VALUES ({cid_b}, {pid}, {b_amt:.2f}, '{b_reason}', '{b_st}');"
                    )

    # Plant 2 orphan child_b rows with NULL parent_id -> triggers SQLite NOT IN (SELECT parent_id ...) trap!
    for k in range(2):
        cid_b += 1
        lines.append(
            f"INSERT INTO {d.child_b_table} VALUES ({cid_b}, NULL, {18.50 + k * 4.0:.2f}, '{d.child_b_reasons[k]}', '{d.child_b_statuses[0]}');"
        )

    return "\n".join(lines)


def create_in_memory_db(schema_sql: str, seed_sql: str) -> sqlite3.Connection:
    """Create and populate an in-memory SQLite DB."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(schema_sql)
    conn.executescript(seed_sql)
    return conn
