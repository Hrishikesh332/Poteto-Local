//! macOS scripts: AppleScript (System Events, app dictionaries) and built-in tools.
//! User text is always passed through `argv`, never spliced into the source.

use crate::fields::FieldWrite;
use crate::script::Script;

pub fn open_app(name: &str) -> Script {
    Script::Exec { program: "open".into(), args: vec!["-a".into(), name.into()], stdin: None }
}

pub fn switch_to_app(name: &str) -> Script {
    Script::apple("on run argv\ntell application (item 1 of argv) to activate\nreturn \"OK\"\nend run", vec![name.into()])
}

pub fn quit_app(name: &str) -> Script {
    Script::apple("on run argv\ntell application (item 1 of argv) to quit\nreturn \"OK\"\nend run", vec![name.into()])
}

pub fn active_window() -> Script {
    Script::apple(
        r#"on run argv
tell application "System Events"
  set p to first application process whose frontmost is true
  set appName to name of p
  set winTitle to ""
  try
    set winTitle to name of front window of p
  end try
end tell
return appName & tab & winTitle
end run"#,
        vec![],
    )
}

pub fn list_apps() -> Script {
    Script::apple(
        r#"on run argv
tell application "System Events" to set names to name of every application process whose background only is false
set AppleScript's text item delimiters to linefeed
return names as text
end run"#,
        vec![],
    )
}

pub fn type_text(text: &str) -> Script {
    Script::apple(
        r#"on run argv
set t to item 1 of argv
set AppleScript's text item delimiters to linefeed
set parts to text items of t
tell application "System Events"
  repeat with i from 1 to count of parts
    keystroke (item i of parts)
    if i < (count of parts) then key code 36
  end repeat
end tell
return "OK"
end run"#,
        vec![text.into()],
    )
}

/// Search the front window's accessibility tree for an element whose name or
/// description matches (exact first, then contains) and click it.
pub fn click_element(name: &str) -> Script {
    Script::apple(
        r#"on run argv
set target to item 1 of argv
tell application "System Events"
  set p to first application process whose frontmost is true
  if (count of windows of p) is 0 then return "NO_WINDOW"
  set els to entire contents of front window of p
  set best to missing value
  ignoring case
    repeat with e in els
      set n to ""
      try
        set n to (name of e) as text
      end try
      if n is "" or n is "missing value" then
        try
          set n to (description of e) as text
        end try
      end if
      if n is not "" and n is not "missing value" then
        if n is target then
          set best to e
          exit repeat
        else if best is missing value and n contains target then
          set best to e
        end if
      end if
    end repeat
  end ignoring
  if best is missing value then return "NOT_FOUND"
  click best
  set label to ""
  try
    set label to (name of best) as text
  end try
  return "CLICKED" & tab & ((role of best) as text) & tab & label
end tell
end run"#,
        vec![name.into()],
    )
}

pub fn list_elements() -> Script {
    Script::apple(
        r#"on run argv
set wanted to {"AXButton", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXMenuButton", "AXLink", "AXTextField", "AXTextArea", "AXTab", "AXComboBox", "AXSlider"}
set out to {}
tell application "System Events"
  set p to first application process whose frontmost is true
  if (count of windows of p) is 0 then return "NO_WINDOW"
  set els to entire contents of front window of p
  repeat with e in els
    if (count of out) > 60 then exit repeat
    try
      set r to (role of e) as text
      if wanted contains r then
        set n to ""
        try
          set n to (name of e) as text
        end try
        if n is "" or n is "missing value" then
          try
            set n to (description of e) as text
          end try
        end if
        if n is not "" and n is not "missing value" then set end of out to (r & tab & n)
      end if
    end try
  end repeat
end tell
set AppleScript's text item delimiters to linefeed
return out as text
end run"#,
        vec![],
    )
}

/// Menu path like ["File", "Export…"]; deeper paths walk sub-menus.
pub fn click_menu(path: &[String]) -> Script {
    Script::apple(
        r#"on run argv
tell application "System Events"
  set p to first application process whose frontmost is true
  tell p
    set m to menu (item 1 of argv) of menu bar 1
    set n to count of argv
    if n is 1 then
      click menu bar item (item 1 of argv) of menu bar 1
      return "OK"
    end if
    repeat with i from 2 to n - 1
      set m to menu (item i of argv) of menu item (item i of argv) of m
    end repeat
    click menu item (item n of argv) of m
  end tell
end tell
return "OK"
end run"#,
        path.to_vec(),
    )
}

pub fn volume(action: &str, level: Option<u8>) -> Script {
    let src = match action {
        "up" => "set v to output volume of (get volume settings)\nset volume output volume (v + 12)",
        "down" => "set v to output volume of (get volume settings)\nset volume output volume (v - 12)",
        "mute" => "set volume output muted true",
        "unmute" => "set volume output muted false",
        _ => "set volume output volume (item 1 of argv as integer)",
    };
    let args = if action == "set" { vec![level.unwrap_or(50).to_string()] } else { vec![] };
    Script::apple(format!("on run argv\n{src}\nreturn \"OK\"\nend run"), args)
}

pub fn open_target(target: &str) -> Script {
    Script::Exec { program: "open".into(), args: vec![target.into()], stdin: None }
}

pub fn find_files(query: &str) -> Script {
    let home = dirs::home_dir().map(|h| h.display().to_string()).unwrap_or_else(|| "/Users".into());
    Script::Exec { program: "mdfind".into(), args: vec!["-onlyin".into(), home, "-name".into(), query.into()], stdin: None }
}

pub fn read_clipboard() -> Script {
    Script::exec("pbpaste", &[])
}

pub fn write_clipboard(text: &str) -> Script {
    Script::Exec { program: "pbcopy".into(), args: vec![], stdin: Some(text.into()) }
}

pub fn screenshot(path: &str) -> Script {
    // -x: no sound. Then shrink to at most 1600 px so vision prompts stay small.
    Script::Exec {
        program: "sh".into(),
        args: vec![
            "-c".into(),
            "screencapture -x -t png \"$1\" && sips -Z 1600 \"$1\" >/dev/null && echo \"$1\"".into(),
            "sh".into(),
            path.into(),
        ],
        stdin: None,
    }
}

pub fn new_note(title: &str, body: &str) -> Script {
    Script::apple(
        r#"on run argv
tell application "Notes"
  make new note with properties {name:(item 1 of argv), body:(item 2 of argv)}
  activate
end tell
return "OK"
end run"#,
        vec![title.into(), body.into()],
    )
}

pub fn dark_mode(on: bool) -> Script {
    Script::apple(
        "on run argv\ntell application \"System Events\" to tell appearance preferences to set dark mode to (item 1 of argv is \"true\")\nreturn \"OK\"\nend run",
        vec![on.to_string()],
    )
}

pub fn notify(title: &str, text: &str) -> Script {
    Script::apple(
        "on run argv\ndisplay notification (item 2 of argv) with title (item 1 of argv)\nreturn \"OK\"\nend run",
        vec![title.into(), text.into()],
    )
}

pub fn lock_screen() -> Script {
    Script::exec("pmset", &["displaysleepnow"])
}

// ---- form fields (list_fields / read_field / set_field) ---------------------

/// Handlers shared by the list and write scripts, so both see the same
/// fields in the same order with the same labels. Plain constant: no user
/// text in here.
///
/// Output uses RS (character id 30) between records and US (character id 31)
/// between units, and `hfClean` replaces those two characters in any text,
/// so labels and values can hold tabs and newlines. A value is sent as
/// `=<text>`; an empty unit means no value.
const FIELDS_AS: &str = r#"
on hfText(v)
	try
		if v is missing value then return ""
		return v as text
	on error
		return ""
	end try
end hfText

on hfClean(t)
	set t to t as text
	set AppleScript's text item delimiters to {character id 30, character id 31}
	set parts to text items of t
	set AppleScript's text item delimiters to " "
	set t to parts as text
	set AppleScript's text item delimiters to ""
	return t
end hfClean

on hfFields(w)
	set wanted to {"AXTextField", "AXTextArea", "AXCheckBox", "AXRadioButton", "AXComboBox", "AXPopUpButton"}
	set found to {}
	tell application "System Events"
		set els to entire contents of w
		repeat with e in els
			try
				if wanted contains ((role of e) as text) then set end of found to (contents of e)
			end try
			if (count of found) > 99 then exit repeat
		end repeat
	end tell
	return found
end hfFields

on hfLabel(e)
	set n to ""
	tell application "System Events"
		try
			set n to my hfText(value of attribute "AXTitle" of e)
		end try
		if n is "" then
			try
				set t to value of attribute "AXTitleUIElement" of e
				set n to my hfText(value of t)
				if n is "" then set n to my hfText(name of t)
			end try
		end if
		if n is "" then
			try
				set n to my hfText(value of attribute "AXDescription" of e)
			end try
		end if
		if n is "" then
			try
				set n to my hfText(value of attribute "AXHelp" of e)
			end try
		end if
	end tell
	return my hfClean(n)
end hfLabel

on hfState(e, mx)
	set v to missing value
	set ro to false
	set pw to false
	set tr to false
	tell application "System Events"
		set r to (role of e) as text
		if r is "AXCheckBox" or r is "AXRadioButton" then
			try
				set k to (value of e) as integer
				if k is 1 then
					set v to "on"
				else if k is 0 then
					set v to "off"
				else
					set v to "mixed"
				end if
			end try
		else
			set sr to ""
			try
				set sr to my hfText(subrole of e)
			end try
			if sr is "AXSecureTextField" then
				set pw to true
			else
				try
					set v to my hfText(value of e)
				end try
				if r is not "AXPopUpButton" then
					try
						if not (settable of attribute "AXValue" of e) then set ro to true
					end try
				end if
			end if
		end if
	end tell
	if v is not missing value then
		if (length of v) > mx then
			set v to text 1 thru mx of v
			set tr to true
		end if
		set v to my hfClean(v)
	end if
	return {v, ro, pw, tr}
end hfState

on hfRecord(e, mx)
	set sep to character id 31
	set fstate to my hfState(e, mx)
	set en to true
	tell application "System Events"
		set r to (role of e) as text
		try
			set en to enabled of e
		end try
	end tell
	set v to item 1 of fstate
	if v is missing value then
		set vt to ""
	else
		set vt to "=" & v
	end if
	return (my hfLabel(e)) & sep & r & sep & vt & sep & (my hfText(en)) & sep & ((item 2 of fstate) as text) & sep & ((item 3 of fstate) as text) & sep & ((item 4 of fstate) as text)
end hfRecord

on hfReply(rstatus, av, cv, why, opts)
	set sep to character id 31
	if av is missing value then
		set avt to ""
	else
		set avt to "=" & av
	end if
	if cv is missing value then
		set cvt to ""
	else
		set cvt to "=" & (my hfClean(cv))
	end if
	set cleaned to {}
	repeat with o in opts
		set end of cleaned to my hfClean(contents of o)
	end repeat
	set AppleScript's text item delimiters to (character id 30)
	set ot to cleaned as text
	set AppleScript's text item delimiters to ""
	return "HF1" & sep & rstatus & sep & avt & sep & cvt & sep & why & sep & ot
end hfReply
"#;

/// The front window's form fields (text fields and areas, check boxes,
/// option buttons, combo boxes, pop-up buttons), in `entire contents` order:
/// `HF1 US pid US title` then one RS-separated record per field:
/// `label US role US [=value] US enabled US readOnly US password US truncated`.
/// argv: max value length.
pub fn list_fields(max_value: usize) -> Script {
    Script::apple(
        format!(
            r#"{FIELDS_AS}
on run argv
	set mx to (item 1 of argv) as integer
	tell application "System Events"
		set p to first application process whose frontmost is true
		if (count of windows of p) is 0 then return "NO_WINDOW"
		set w to front window of p
		set procId to (unix id of p) as text
		set ttl to ""
		try
			set ttl to my hfText(name of w)
		end try
	end tell
	set out to {{"HF1" & (character id 31) & procId & (character id 31) & (my hfClean(ttl))}}
	repeat with e in my hfFields(w)
		set end of out to my hfRecord(contents of e, mx)
	end repeat
	set AppleScript's text item delimiters to (character id 30)
	set t to out as text
	set AppleScript's text item delimiters to ""
	return t
end run"#
        ),
        vec![max_value.to_string()],
    )
}

/// Write one field and read it back. argv: pid, index, count, label, role,
/// op (text/toggle/radio/choice), text, on (true/false), max. Replies through
/// `hfReply`: `stale` unless the front process, the field count, and the
/// target's label and role still match the snapshot.
pub fn write_field(w: &FieldWrite) -> Script {
    Script::apple(
        format!(
            r#"{FIELDS_AS}
on run argv
	set procId to (item 1 of argv) as integer
	set idx to (item 2 of argv) as integer
	set cnt to (item 3 of argv) as integer
	set wantName to item 4 of argv
	set wantRole to item 5 of argv
	set op to item 6 of argv
	set txt to item 7 of argv
	set wantOn to ((item 8 of argv) is "true")
	set mx to (item 9 of argv) as integer
	tell application "System Events"
		set p to first application process whose frontmost is true
		if (unix id of p) is not procId then return my hfReply("stale", missing value, missing value, "", {{}})
		if (count of windows of p) is 0 then return my hfReply("stale", missing value, missing value, "", {{}})
		set w to front window of p
	end tell
	set els to my hfFields(w)
	if (count of els) is not cnt or idx < 1 or idx > (count of els) then return my hfReply("stale", missing value, missing value, "", {{}})
	set e to item idx of els
	set lbl to my hfLabel(e)
	considering case
		set sameName to (lbl is wantName)
	end considering
	if not sameName then return my hfReply("stale", missing value, missing value, "", {{}})
	tell application "System Events"
		if ((role of e) as text) is not wantRole then return my hfReply("stale", missing value, missing value, "", {{}})
		set en to true
		try
			set en to enabled of e
		end try
		if en is false then return my hfReply("disabled", missing value, missing value, "", {{}})
	end tell
	set chosen to missing value
	if op is "text" then
		tell application "System Events"
			set sr to ""
			try
				set sr to my hfText(subrole of e)
			end try
			if sr is "AXSecureTextField" then return my hfReply("unsupported", missing value, missing value, "it is a password field", {{}})
			set canSet to true
			try
				set canSet to settable of attribute "AXValue" of e
			end try
			if canSet is false then return my hfReply("readonly", missing value, missing value, "", {{}})
			try
				set focused of e to true
			end try
			set value of e to txt
		end tell
	else if op is "toggle" or op is "radio" then
		if op is "radio" and not wantOn then return my hfReply("unsupported", missing value, missing value, "an option can't be turned off", {{}})
		repeat 2 times
			tell application "System Events"
				set cur to ((value of e) as integer) is 1
				if cur is wantOn then exit repeat
				click e
			end tell
			delay 0.1
		end repeat
	else if op is "choice" then
		tell application "System Events"
			click e
			delay 0.3
			set menuItems to {{}}
			try
				set menuItems to menu items of menu 1 of e
			end try
			set optionNames to {{}}
			set picked to missing value
			repeat with m in menuItems
				set n to my hfText(name of m)
				if n is not "" then
					set end of optionNames to n
					if picked is missing value and n is txt then set picked to contents of m
				end if
			end repeat
			if picked is missing value then
				set pre to {{}}
				repeat with m in menuItems
					set n to my hfText(name of m)
					if n is not "" and n starts with txt then set end of pre to contents of m
				end repeat
				if (count of pre) is 1 then set picked to item 1 of pre
			end if
			if picked is missing value then
				key code 53
				return my hfReply("no_option", missing value, missing value, "", optionNames)
			end if
			set chosen to my hfText(name of picked)
			click picked
		end tell
	else
		return my hfReply("unsupported", missing value, missing value, "unknown operation", {{}})
	end if
	delay 0.15
	set fstate to my hfState(e, mx)
	return my hfReply("ok", item 1 of fstate, chosen, "", {{}})
end run"#
        ),
        vec![
            w.window.to_string(),
            w.index.to_string(),
            w.count.to_string(),
            w.name.clone(),
            w.control_type.clone(),
            w.op.to_string(),
            w.text.clone(),
            w.on.to_string(),
            w.max.to_string(),
        ],
    )
}
