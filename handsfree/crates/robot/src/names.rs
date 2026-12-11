//! What the simulated home holds, for instant (Stage-0) phrase matching.
//! The simulator owns the truth and resolves every name again; these lists
//! only decide whether a phrase is about the home at all. Keep them in step
//! with `sim/homesim/world.py` and `devices.py` (a sim test checks this).

/// Things the robots can fetch (names and aliases).
pub const OBJECTS: &[&str] = &[
    "white mug", "mug", "cup", "coffee mug", "white cup",
    "lime", "sponge", "dish sponge", "knife", "kitchen knife",
    "bleach", "bleach bottle", "cleaner", "cleaning bottle", "toilet cleaner",
    "apple", "red apple", "lemon", "blue mug", "blue cup", "teal mug", "green mug", "kiwi", "kiwi fruit",
    "tv remote", "remote", "remote control", "water bottle", "bottle", "water",
    "pill bottle", "pills", "medicine", "medication", "tablets", "vitamins", "supplements",
    "rubber duck", "duck", "toy", "toy duck",
    "phone", "mobile", "smartphone", "cell phone", "glasses", "reading glasses", "spectacles",
    "watch", "wrist watch", "wristwatch", "sock", "socks", "dirty sock", "keys", "house keys", "key", "pen", "biro",
];

/// Words that make a fetch a medication fetch (asked about first).
pub const MEDICATION: &[&str] = &["pill", "pills", "medicine", "medication", "tablets", "vitamins", "supplements", "meds"];

/// Surfaces and containers things can be put on or in.
pub const PLACES: &[&str] = &[
    "kitchen counter", "counter", "worktop", "countertop", "sink", "kitchen sink", "stove", "cooker", "hob",
    "kitchen table", "table", "dining table", "fruit bowl", "bowl", "fruit basket", "coffee table", "living room table",
    "tv stand", "tv table", "tv cabinet", "media unit", "shelf", "living room shelf", "sideboard", "console",
    "bed", "nightstand", "bedside table", "night stand", "bedside", "laundry basket", "laundry", "hamper", "basket",
    "desk", "study desk", "work desk", "floor",
];

pub const ROOMS: &[&str] = &[
    "kitchen", "living room", "lounge", "living area", "sitting room", "bedroom", "study", "office", "home office",
];

/// Smart devices (names and aliases), and the general words for lights.
pub const DEVICES: &[&str] = &[
    "kitchen light", "kitchen lights", "kitchen lamp", "living room light", "living room lights", "lounge light", "main light",
    "bedroom light", "bedroom lights", "fan light", "study light", "study lights", "office light",
    "desk lamp", "reading lamp", "bedside lamp", "bed lamp", "night light", "nightstand lamp",
    "tv", "television", "telly", "fan", "ceiling fan", "bedroom fan",
    "stove", "hob", "cooktop", "cooker", "burners", "oven", "kettle", "electric kettle",
    "fridge", "refrigerator", "fridge door", "living room blinds", "blinds", "shades", "curtains",
    "bedroom blinds", "bedroom shades", "bedroom curtains", "front door", "door", "main door",
    "thermostat", "heating", "heater", "air conditioning", "ac",
    "microwave", "microwave oven", "microwave door", "washing machine", "washer", "laundry machine", "washer dryer",
    "lights", "light", "lamps", "lamp", "lighting", "all lights", "all the lights", "all of the lights", "everything",
];

pub const ROBOTS: &[(&str, &str)] = &[
    ("stretch", "stretch"), ("the helper robot", "helper"), ("helper robot", "helper"), ("the helper", "helper"),
    ("helper", "helper"), ("lekiwi", "helper"), ("the vacuum", "vacuum"), ("robot vacuum", "vacuum"),
    ("the robot vacuum", "vacuum"), ("vacuum", "vacuum"), ("the hoover", "vacuum"), ("the robot", ""), ("robot", ""),
];

/// Heat sources: switching one on is read back and confirmed first.
pub const HEAT: &[&str] = &["stove", "hob", "cooktop", "cooker", "burner", "burners", "oven", "kettle", "microwave"];

/// Scenes: (spoken forms, scene name).
pub const SCENES: &[(&str, &str)] = &[
    ("good ?night|goodnight|bed ?time|night (?:mode|scene)|i'?m going to bed|going to bed|time for bed", "good night"),
    ("movie (?:mode|time|night|scene)|cinema mode|film mode", "movie"),
    ("morning (?:mode|scene)|wake up (?:mode|scene)", "morning"),
    ("away (?:mode|scene)|i'?m (?:leaving|going out|heading out|off out)|leaving the house", "away"),
    ("(?:i'?m|we'?re) (?:home|back)|welcome home|home (?:mode|scene)", "home"),
];
