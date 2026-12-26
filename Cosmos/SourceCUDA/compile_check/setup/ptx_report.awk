# ptx_report.awk: read one PTX module, list what it holds, refuse what the
# later NVIDIA stages or the library's contract refuse.
#
#   entry <name> <parameter bytes>     one line per kernel
#   stack <bytes>                      largest local depot of any function
#   error <text>                       one line per finding; exit status 1
#
# Sources: 32,764-byte limit, CUDA C++ Programming Guide 13.0.2, 18.5.10.3.
# System calls that need no definition: PTX Writer's Guide to
# Interoperability, "System Calls" (vprintf, malloc, free, __assertfail).

function align_up(offset, alignment)
{
  return int((offset + alignment - 1) / alignment) * alignment
}

function fail(text)
{
  print "error " text
  failed = 1
}

# Bytes after placing one .param declaration at offset.
function place_parameter(line, offset,    alignment, size, m)
{
  alignment = 1
  if (line ~ /\.b8 [^ ]*\[[0-9]+\]/)
  {
    if (match(line, /\.align [0-9]+/))
    {
      alignment = substr(line, RSTART + 7, RLENGTH - 7) + 0
    }
    match(line, /\[[0-9]+\]/)
    size = substr(line, RSTART + 1, RLENGTH - 2) + 0
  }
  else
  {
    match(line, /\.[busf](8|16|32|64)/)
    size = substr(line, RSTART + 2, RLENGTH - 2) / 8
    alignment = size
  }
  return align_up(offset, alignment) + size
}

# The name that follows .entry or .func, past an optional "(... retval)".
function declared_name(line)
{
  sub(/^.*\.(entry|func)[ \t]*/, "", line)
  sub(/^\([^)]*\)[ \t]*/, "", line)
  sub(/^\.noreturn[ \t]*/, "", line)
  sub(/[^A-Za-z0-9_$].*$/, "", line)
  return line
}

/^[ \t]*\/\// { next }

/^\.extern \.func/ { externals[declared_name($0)] = 1; next }

/^(\.visible |\.weak )?\.entry / || /^\.entry / {
  current = declared_name($0)
  entries[++entry_count] = current
  parameter_bytes[current] = 0
  in_entry_parameters = 1
  defined[current] = 1
  next
}

/^(\.visible |\.weak )?\.func/ {
  current = declared_name($0)
  in_entry_parameters = 0
  next
}

in_entry_parameters && /\.param/ {
  parameter_bytes[current] = place_parameter($0, parameter_bytes[current])
  next
}

/^\)/ { in_entry_parameters = 0 }

/^\{/ { defined[current] = 1 }

/__local_depot[0-9]*\[[0-9]+\]/ && /\.local/ {
  match($0, /\[[0-9]+\]/)
  bytes = substr($0, RSTART + 1, RLENGTH - 2) + 0
  if (bytes > stack) { stack = bytes }
}

/^[ \t]*(@!?%p[0-9]+ )?call/ {
  line = $0
  sub(/^[^,(]*\([^)]*\),/, "", line)   # call (retval0), callee, (params);
  sub(/^[ \t]*(@!?%p[0-9]+ )?call[.a-z]*[ \t]*/, "", line)
  gsub(/^[ \t]+/, "", line)
  sub(/[^A-Za-z0-9_$%].*$/, "", line)
  if (line != "" && line !~ /^%/) { calls[current, line] = 1; callee[line] = 1 }
}

END {
  for (i = 1; i <= entry_count; ++i)
  {
    print "entry", entries[i], parameter_bytes[entries[i]]
    if (parameter_bytes[entries[i]] > 32764)
    {
      fail("kernel " entries[i] " takes " parameter_bytes[entries[i]] \
        " bytes of parameters; the limit is 32764")
    }
  }
  print "stack", stack + 0
  if (entry_count == 0)
  {
    fail("no kernel in the PTX, so no code was checked for the device." \
      " A kernel template is compiled only when something launches it or" \
      " instantiates it explicitly")
  }
  for (name in externals)
  {
    if (name ~ /^(malloc|free|_Znwm|_Znam|_ZdlPv|_ZdaPv|_ZdlPvm|_ZdaPvm)$/)
    {
      fail("device code allocates memory (" name \
        "); Cosmos/VEHICLE_LIBRARY.md, Host and device, forbids it")
    }
    else if (name != "vprintf" && name != "__assertfail" && !(name in defined))
    {
      fail("device function " name " is declared but not defined in this" \
        " file; nvcc finds it elsewhere only in separate compilation (-rdc)")
    }
  }
  # Recursion: transitive closure of the calls between defined functions.
  for (b in defined)
  {
    for (a in defined)
    {
      if ((a, b) in calls)
      {
        for (c in defined)
        {
          if ((b, c) in calls) { calls[a, c] = 1 }
        }
      }
    }
  }
  for (name in defined)
  {
    if ((name, name) in calls)
    {
      fail("device function " name " is recursive;" \
        " Cosmos/VEHICLE_LIBRARY.md, Host and device, forbids it")
    }
  }
  exit failed
}
