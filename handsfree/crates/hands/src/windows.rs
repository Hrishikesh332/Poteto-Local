//! Windows scripts: PowerShell 5.1 (built into Windows 10/11), UI Automation
//! for buttons and fields, and WScript.Shell for keys. Every script is sent
//! with `-EncodedCommand`; user text appears only as single-quoted literals.

use crate::keys;
use crate::fields::FieldWrite;
use crate::script::{ps_data, ps_quote, Script};

const USER32: &str = r#"
Add-Type @"
using System; using System.Text; using System.Runtime.InteropServices;
public class HfUser32 {
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern int GetWindowText(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
  [DllImport("user32.dll")] public static extern void mouse_event(int f, int x, int y, int d, int e);
}
"@
"#;

/// Find an app in the Start menu (exact name first, then the shortest
/// containing match) and launch it; fall back to running the name directly.
pub fn open_app(name: &str) -> Script {
    Script::ps(format!(
        r#"$q = {q}
$apps = @(Get-StartApps | Where-Object {{ $_.Name.IndexOf($q, [StringComparison]::OrdinalIgnoreCase) -ge 0 }})
$app = $apps | Where-Object {{ $_.Name -ieq $q }} | Select-Object -First 1
if (-not $app) {{ $app = $apps | Sort-Object {{ $_.Name.Length }} | Select-Object -First 1 }}
if ($app) {{ Start-Process ("shell:AppsFolder\" + $app.AppID); "OPENED`t" + $app.Name }}
else {{ try {{ Start-Process $q -ErrorAction Stop; "OPENED`t" + $q }} catch {{ "NOT_FOUND" }} }}"#,
        q = ps_quote(name)
    ))
}

pub fn switch_to_app(name: &str) -> Script {
    Script::ps(format!(
        r#"$q = {q}
$p = Get-Process | Where-Object {{ $_.MainWindowHandle -ne 0 -and ($_.ProcessName -like "*$q*" -or $_.MainWindowTitle.IndexOf($q, [StringComparison]::OrdinalIgnoreCase) -ge 0) }} | Select-Object -First 1
if (-not $p) {{ "NOT_FOUND"; return }}
$ws = New-Object -ComObject WScript.Shell
[void]$ws.AppActivate($p.Id)
"OK`t" + $p.ProcessName"#,
        q = ps_quote(name)
    ))
}

pub fn quit_app(name: &str) -> Script {
    // CloseMainWindow asks the app to close normally, so it can offer to save.
    Script::ps(format!(
        r#"$q = {q}
$ps = @(Get-Process | Where-Object {{ $_.MainWindowHandle -ne 0 -and ($_.ProcessName -like "*$q*" -or $_.MainWindowTitle.IndexOf($q, [StringComparison]::OrdinalIgnoreCase) -ge 0) }})
if ($ps.Count -eq 0) {{ "NOT_FOUND"; return }}
foreach ($p in $ps) {{ [void]$p.CloseMainWindow() }}
"OK`t" + (($ps | ForEach-Object {{ $_.ProcessName }}) -join ', ')"#,
        q = ps_quote(name)
    ))
}

pub fn active_window() -> Script {
    Script::ps(format!(
        r#"{USER32}
$h = [HfUser32]::GetForegroundWindow()
$sb = New-Object System.Text.StringBuilder 512
[void][HfUser32]::GetWindowText($h, $sb, 512)
$procId = 0
[void][HfUser32]::GetWindowThreadProcessId($h, [ref]$procId)
$p = Get-Process -Id $procId -ErrorAction SilentlyContinue
$p.ProcessName + "`t" + $sb.ToString()"#
    ))
}

pub fn list_apps() -> Script {
    Script::ps("Get-Process | Where-Object { $_.MainWindowTitle } | ForEach-Object { $_.ProcessName + ': ' + $_.MainWindowTitle }")
}

pub fn send_keys(sendkeys: &str) -> Script {
    Script::ps(format!(
        "$ws = New-Object -ComObject WScript.Shell\n$ws.SendKeys({})\n'OK'",
        ps_quote(sendkeys)
    ))
}

pub fn type_text(text: &str) -> Script {
    send_keys(&keys::sendkeys_escape(text))
}

/// Run once on the warm PowerShell host at start: compiles the `HfUser32`
/// helper (Add-Type skips identical source after the first time) and loads UI
/// Automation, so the first real action doesn't pay for either.
pub fn warmup() -> String {
    format!("{USER32}\nAdd-Type -AssemblyName UIAutomationClient, UIAutomationTypes\n'OK'")
}

const UIA: &str = r#"
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$root = [System.Windows.Automation.AutomationElement]::FromHandle([HfUser32]::GetForegroundWindow())
$all = $root.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
"#;

/// UI Automation: find by Name (exact, then contains) and Invoke/Toggle/Select,
/// falling back to a mouse click at the element's centre.
pub fn click_element(name: &str) -> Script {
    Script::ps(format!(
        r#"{USER32}{UIA}
$target = {q}
$best = $null
foreach ($e in $all) {{
  $n = $e.Current.Name
  if (-not $n) {{ continue }}
  if ($n -ieq $target) {{ $best = $e; break }}
  if (-not $best -and $n.IndexOf($target, [StringComparison]::OrdinalIgnoreCase) -ge 0) {{ $best = $e }}
}}
if (-not $best) {{ "NOT_FOUND"; return }}
$pat = $null
if ($best.TryGetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern, [ref]$pat)) {{ $pat.Invoke(); "CLICKED`t" + $best.Current.Name; return }}
if ($best.TryGetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern, [ref]$pat)) {{ $pat.Toggle(); "CLICKED`t" + $best.Current.Name; return }}
if ($best.TryGetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern, [ref]$pat)) {{ $pat.Select(); "CLICKED`t" + $best.Current.Name; return }}
$r = $best.Current.BoundingRectangle
[void][HfUser32]::SetCursorPos([int]($r.X + $r.Width / 2), [int]($r.Y + $r.Height / 2))
[HfUser32]::mouse_event(2, 0, 0, 0, 0); [HfUser32]::mouse_event(4, 0, 0, 0, 0)
"CLICKED`t" + $best.Current.Name"#,
        q = ps_quote(name)
    ))
}

pub fn list_elements() -> Script {
    Script::ps(format!(
        r#"{USER32}{UIA}
$types = @('Button','CheckBox','RadioButton','Hyperlink','Edit','TabItem','ComboBox','MenuItem','ListItem','Slider')
$out = @()
foreach ($e in $all) {{
  if ($out.Count -gt 60) {{ break }}
  $t = $e.Current.ControlType.ProgrammaticName -replace 'ControlType\.', ''
  if ($types -contains $t -and $e.Current.Name) {{ $out += ($t + "`t" + $e.Current.Name) }}
}}
$out -join "`n""#
    ))
}

pub fn volume(action: &str, level: Option<u8>) -> Script {
    // 175 = volume up, 174 = volume down, 173 = mute toggle; each step is 2%.
    let body = match action {
        "up" => "1..6 | ForEach-Object { $ws.SendKeys([char]175) }".to_string(),
        "down" => "1..6 | ForEach-Object { $ws.SendKeys([char]174) }".to_string(),
        "mute" | "unmute" => "$ws.SendKeys([char]173)".to_string(),
        _ => format!(
            "1..50 | ForEach-Object {{ $ws.SendKeys([char]174) }}\n1..{} | ForEach-Object {{ $ws.SendKeys([char]175) }}",
            (level.unwrap_or(50) as u32 / 2).max(1)
        ),
    };
    Script::ps(format!("$ws = New-Object -ComObject WScript.Shell\n{body}\n'OK'"))
}

pub fn open_target(target: &str) -> Script {
    Script::ps(format!("Start-Process {}\n'OK'", ps_quote(target)))
}

pub fn find_files(query: &str, limit: usize) -> Script {
    Script::ps(format!(
        r#"$q = {q}
$roots = @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('MyDocuments'), (Join-Path $env:USERPROFILE 'Downloads'), [Environment]::GetFolderPath('MyPictures')) | Where-Object {{ Test-Path $_ }}
Get-ChildItem -Path $roots -Recurse -Depth 4 -File -ErrorAction SilentlyContinue |
  Where-Object {{ $_.Name.IndexOf($q, [StringComparison]::OrdinalIgnoreCase) -ge 0 }} |
  Sort-Object LastWriteTime -Descending | Select-Object -First {limit} -ExpandProperty FullName"#,
        q = ps_quote(query)
    ))
}

pub fn read_clipboard() -> Script {
    Script::ps("Get-Clipboard -Raw")
}

pub fn write_clipboard(text: &str) -> Script {
    Script::ps(format!("Set-Clipboard -Value {}\n'OK'", ps_quote(text)))
}

pub fn screenshot(path: &str) -> Script {
    Script::ps(format!(
        r#"Add-Type -AssemblyName System.Windows.Forms, System.Drawing
$b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
$bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size)
$scale = [Math]::Min(1.0, 1600 / $b.Width)
$small = New-Object System.Drawing.Bitmap $bmp, ([int]($b.Width * $scale)), ([int]($b.Height * $scale))
$small.Save({p}, [System.Drawing.Imaging.ImageFormat]::Png)
{p}"#,
        p = ps_quote(path)
    ))
}

/// Notes on Windows: a text file in Documents\Handsfree Notes, opened in Notepad.
pub fn new_note(title: &str, body: &str) -> Script {
    Script::ps(format!(
        r#"$dir = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'Handsfree Notes'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$name = ({t} -replace '[\\/:*?"<>|]', '_') + '.txt'
$file = Join-Path $dir $name
Set-Content -Path $file -Value ({t} + "`r`n`r`n" + {b}) -Encoding UTF8
Start-Process notepad.exe $file
$file"#,
        t = ps_quote(title),
        b = ps_quote(body)
    ))
}

pub fn dark_mode(on: bool) -> Script {
    let v = if on { 0 } else { 1 };
    Script::ps(format!(
        r#"$k = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize'
Set-ItemProperty -Path $k -Name AppsUseLightTheme -Value {v}
Set-ItemProperty -Path $k -Name SystemUsesLightTheme -Value {v}
'OK'"#
    ))
}

pub fn notify(title: &str, text: &str) -> Script {
    Script::ps(format!(
        r#"Add-Type -AssemblyName System.Windows.Forms, System.Drawing
$n = New-Object System.Windows.Forms.NotifyIcon
$n.Icon = [System.Drawing.SystemIcons]::Information
$n.Visible = $true
$n.ShowBalloonTip(6000, {t}, {x}, [System.Windows.Forms.ToolTipIcon]::Info)
Start-Sleep -Seconds 7
$n.Dispose()
'OK'"#,
        t = ps_quote(title),
        x = ps_quote(text)
    ))
}

pub fn lock_screen() -> Script {
    Script::exec("rundll32.exe", &["user32.dll,LockWorkStation"])
}

// ---- form fields (list_fields / read_field / set_field) ---------------------

/// Shared by the list and write scripts, so both see the same fields in the
/// same order with the same labels. Plain constant: no user text in here.
///
/// - `Get-HfFieldElements`: Edit, ComboBox, CheckBox, RadioButton and
///   writable value-bearing Document controls under `$root`, in tree order;
///   the Edit inside an editable ComboBox is skipped (the ComboBox stands for
///   it); at most 100.
/// - `Get-HfLabel`: Name, else LabeledBy's Name, else HelpText.
/// - `Get-HfState`: the value (ValuePattern / TogglePattern /
///   SelectionItemPattern / SelectionPattern), read-only, password, cut to `$max`.
/// - `Out-HfJson`: one line of JSON with every non-ASCII character escaped,
///   so neither the console code page nor the host can mangle it.
const FIELDS_PS: &str = r#"
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
function Get-HfType($e) { ([string]$e.Current.ControlType.ProgrammaticName) -replace '^ControlType\.', '' }
function Get-HfFieldElements($root) {
  $ae = [System.Windows.Automation.AutomationElement]
  $ct = [System.Windows.Automation.ControlType]
  $conds = [System.Windows.Automation.Condition[]]@(
    [System.Windows.Automation.PropertyCondition]::new($ae::ControlTypeProperty, $ct::Edit),
    [System.Windows.Automation.PropertyCondition]::new($ae::ControlTypeProperty, $ct::ComboBox),
    [System.Windows.Automation.PropertyCondition]::new($ae::ControlTypeProperty, $ct::CheckBox),
    [System.Windows.Automation.PropertyCondition]::new($ae::ControlTypeProperty, $ct::RadioButton),
    [System.Windows.Automation.PropertyCondition]::new($ae::ControlTypeProperty, $ct::Document))
  $or = [System.Windows.Automation.OrCondition]::new($conds)
  $walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
  $list = New-Object System.Collections.ArrayList
  foreach ($e in $root.FindAll([System.Windows.Automation.TreeScope]::Descendants, $or)) {
    try {
      $t = Get-HfType $e
      if ($t -eq 'Edit') {
        $p = $walker.GetParent($e)
        if ($p -and (Get-HfType $p) -eq 'ComboBox') { continue }
      }
      if ($t -eq 'Document') {
        $vp = $null
        if (-not $e.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern, [ref]$vp)) { continue }
        if ($vp.Current.IsReadOnly) { continue }
      }
      [void]$list.Add($e)
    } catch { continue }
    if ($list.Count -ge 100) { break }
  }
  ,$list
}
function Get-HfLabel($e) {
  $n = [string]$e.Current.Name
  if (-not [string]::IsNullOrWhiteSpace($n)) { return $n.Trim() }
  try {
    $l = $e.Current.LabeledBy
    if ($l) {
      $n = [string]$l.Current.Name
      if (-not [string]::IsNullOrWhiteSpace($n)) { return $n.Trim() }
    }
  } catch {}
  $n = [string]$e.Current.HelpText
  if (-not [string]::IsNullOrWhiteSpace($n)) { return $n.Trim() }
  ''
}
function Get-HfState($e, $max) {
  $s = @{ value = $null; readOnly = $false; password = $false; truncated = $false }
  $t = Get-HfType $e
  $pat = $null
  if ($t -eq 'CheckBox') {
    if ($e.TryGetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern, [ref]$pat)) {
      $s.value = ([string]$pat.Current.ToggleState).ToLowerInvariant()
    } else { $s.readOnly = $true }
    return $s
  }
  if ($t -eq 'RadioButton') {
    if ($e.TryGetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern, [ref]$pat)) {
      if ($pat.Current.IsSelected) { $s.value = 'on' } else { $s.value = 'off' }
    } else { $s.readOnly = $true }
    return $s
  }
  if ($e.Current.IsPassword) { $s.password = $true; return $s }
  $v = $null
  if ($e.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern, [ref]$pat)) {
    $v = [string]$pat.Current.Value
    if ($t -ne 'ComboBox') { $s.readOnly = [bool]$pat.Current.IsReadOnly }
  } elseif ($t -eq 'ComboBox') {
    if ($e.TryGetCurrentPattern([System.Windows.Automation.SelectionPattern]::Pattern, [ref]$pat)) {
      $sel = $pat.Current.GetSelection()
      if ($sel.Length -gt 0) { $v = [string]$sel[0].Current.Name } else { $v = '' }
    }
  } else {
    $s.readOnly = $true
    if ($e.TryGetCurrentPattern([System.Windows.Automation.TextPattern]::Pattern, [ref]$pat)) {
      $v = [string]$pat.DocumentRange.GetText($max + 1)
    }
  }
  if ($null -ne $v -and $v.Length -gt $max) { $v = $v.Substring(0, $max); $s.truncated = $true }
  $s.value = $v
  $s
}
function Out-HfJson($o) {
  $j = ConvertTo-Json -InputObject $o -Compress -Depth 6
  [regex]::Replace($j, '[^\x00-\x7F]', { param($m) '\u{0:x4}' -f [int][char]$m.Value })
}
"#;

/// The front window's form fields as one line of JSON:
/// `{"window": <hwnd>, "title": "...", "fields": [{"name", "type", "value",
/// "enabled", "readOnly", "password", "truncated"}]}`, or `NO_WINDOW`.
/// Values longer than `max_value` characters are cut.
pub fn list_fields(max_value: usize) -> Script {
    Script::ps(format!(
        r#"{USER32}{FIELDS_PS}
$max = {max_value}
$h = [HfUser32]::GetForegroundWindow()
if ($h -eq [IntPtr]::Zero) {{ 'NO_WINDOW'; return }}
$root = [System.Windows.Automation.AutomationElement]::FromHandle($h)
$sb = New-Object System.Text.StringBuilder 512
[void][HfUser32]::GetWindowText($h, $sb, 512)
$fields = New-Object System.Collections.ArrayList
foreach ($e in (Get-HfFieldElements $root)) {{
  try {{
    $s = Get-HfState $e $max
    [void]$fields.Add([ordered]@{{ name = (Get-HfLabel $e); type = (Get-HfType $e); value = $s.value; enabled = [bool]$e.Current.IsEnabled; readOnly = [bool]$s.readOnly; password = [bool]$s.password; truncated = [bool]$s.truncated }})
  }} catch {{
    [void]$fields.Add([ordered]@{{ name = ''; type = 'Unavailable'; value = $null; enabled = $false; readOnly = $true; password = $false; truncated = $false }})
  }}
}}
Out-HfJson ([ordered]@{{ window = $h.ToInt64(); title = $sb.ToString(); fields = $fields }})"#
    ))
}

/// Write one field of the window in `w` and read it back. Everything about
/// the target, including the text, arrives as base64 JSON ([`ps_data`]).
///
/// The script re-enumerates the window and answers `{"status":"stale"}`
/// unless the field count and the target's label and type still match the
/// snapshot, so a changed window is never written. Other answers: `disabled`,
/// `readonly`, `unsupported` (+`why`), `no_option` (+`options`), or `ok` with
/// `actual` (the read-back) and, for menus, `chosen` (the item picked).
pub fn write_field(w: &FieldWrite) -> Script {
    Script::ps(format!(
        r#"{USER32}{FIELDS_PS}
$hf = {data}
$root = $null
try {{ $root = [System.Windows.Automation.AutomationElement]::FromHandle([IntPtr][int64]$hf.window) }} catch {{}}
if (-not $root) {{ Out-HfJson @{{ status = 'stale' }}; return }}
$els = Get-HfFieldElements $root
$i = [int]$hf.index
if ($els.Count -ne [int]$hf.count -or $i -lt 1 -or $i -gt $els.Count) {{ Out-HfJson @{{ status = 'stale' }}; return }}
$e = $els[$i - 1]
if ((Get-HfLabel $e) -cne [string]$hf.name -or (Get-HfType $e) -cne [string]$hf.type) {{ Out-HfJson @{{ status = 'stale' }}; return }}
if (-not $e.Current.IsEnabled) {{ Out-HfJson @{{ status = 'disabled' }}; return }}
$pat = $null
$chosen = $null
if ($hf.op -eq 'text') {{
  if ($e.Current.IsPassword) {{ Out-HfJson @{{ status = 'unsupported'; why = 'it is a password field' }}; return }}
  if (-not $e.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern, [ref]$pat)) {{ Out-HfJson @{{ status = 'unsupported'; why = 'it does not accept a value' }}; return }}
  if ($pat.Current.IsReadOnly) {{ Out-HfJson @{{ status = 'readonly' }}; return }}
  $pat.SetValue([string]$hf.text)
}} elseif ($hf.op -eq 'toggle') {{
  if (-not $e.TryGetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern, [ref]$pat)) {{ Out-HfJson @{{ status = 'unsupported'; why = 'it cannot be ticked' }}; return }}
  $want = [System.Windows.Automation.ToggleState]::Off
  if ($hf.on) {{ $want = [System.Windows.Automation.ToggleState]::On }}
  for ($k = 0; $k -lt 3 -and $pat.Current.ToggleState -ne $want; $k++) {{ $pat.Toggle(); Start-Sleep -Milliseconds 30 }}
}} elseif ($hf.op -eq 'radio') {{
  if (-not $e.TryGetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern, [ref]$pat)) {{ Out-HfJson @{{ status = 'unsupported'; why = 'it cannot be selected' }}; return }}
  if ($hf.on -and -not $pat.Current.IsSelected) {{ $pat.Select() }}
}} elseif ($hf.op -eq 'choice') {{
  $want = ([string]$hf.text).Trim()
  $ec = $null
  $hasEc = $e.TryGetCurrentPattern([System.Windows.Automation.ExpandCollapsePattern]::Pattern, [ref]$ec)
  if ($hasEc) {{ try {{ $ec.Expand() }} catch {{}}; Start-Sleep -Milliseconds 200 }}
  $itemCond = [System.Windows.Automation.PropertyCondition]::new([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::ListItem)
  $items = @($e.FindAll([System.Windows.Automation.TreeScope]::Descendants, $itemCond))
  $exact = @($items | Where-Object {{ ([string]$_.Current.Name).Trim() -ieq $want }})
  $pick = $null
  if ($exact.Count -ge 1) {{ $pick = $exact[0] }}
  else {{
    $pre = @($items | Where-Object {{ ([string]$_.Current.Name).Trim().StartsWith($want, [StringComparison]::OrdinalIgnoreCase) }})
    if ($pre.Count -eq 1) {{ $pick = $pre[0] }}
  }}
  $sel = $null
  if ($pick -and $pick.TryGetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern, [ref]$sel)) {{
    $sel.Select()
    $chosen = ([string]$pick.Current.Name).Trim()
  }}
  if ($null -eq $chosen) {{
    $vp = $null
    if ($e.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern, [ref]$vp) -and -not $vp.Current.IsReadOnly) {{ $vp.SetValue($want); $chosen = $want }}
  }}
  if ($hasEc) {{ try {{ $ec.Collapse() }} catch {{}} }}
  if ($null -eq $chosen) {{
    $names = @($items | Select-Object -First 30 | ForEach-Object {{ ([string]$_.Current.Name).Trim() }})
    Out-HfJson ([ordered]@{{ status = 'no_option'; options = $names }})
    return
  }}
}} else {{
  Out-HfJson @{{ status = 'unsupported'; why = 'unknown operation' }}
  return
}}
Start-Sleep -Milliseconds 120
$s = Get-HfState $e ([int]$hf.max)
Out-HfJson ([ordered]@{{ status = 'ok'; actual = $s.value; chosen = $chosen }})"#,
        data = ps_data(w)
    ))
}
