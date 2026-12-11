# Locate the CasaCore measures library and its direct dependencies used by src/pointing.cpp.
set(_casacore_hint_roots "")

if(DEFINED CASACORE_ROOT)
  list(APPEND _casacore_hint_roots "${CASACORE_ROOT}")
endif()
if(DEFINED CASACORE_ROOT_DIR)
  list(APPEND _casacore_hint_roots "${CASACORE_ROOT_DIR}")
endif()
if(DEFINED ENV{CASACORE_ROOT})
  list(APPEND _casacore_hint_roots "$ENV{CASACORE_ROOT}")
endif()
if(DEFINED ENV{CASACORE_ROOT_DIR})
  list(APPEND _casacore_hint_roots "$ENV{CASACORE_ROOT_DIR}")
endif()

# Prefer explicit user roots or system packages so mixed conda environments do
# not mix incompatible casacore headers and libraries.
if(_casacore_hint_roots)
  find_path(CASACORE_INCLUDE_DIR casacore/measures/Measures/MDirection.h
    HINTS ${_casacore_hint_roots}
    PATH_SUFFIXES include)
else()
  find_path(CASACORE_INCLUDE_DIR casacore/measures/Measures/MDirection.h
    PATHS /usr/include /usr/local/include
    NO_DEFAULT_PATH)
  if(NOT CASACORE_INCLUDE_DIR)
    find_path(CASACORE_INCLUDE_DIR casacore/measures/Measures/MDirection.h)
  endif()
endif()

if(NOT CASACORE_INCLUDE_DIR)
  message(FATAL_ERROR "Could not find casacore/measures/Measures/MDirection.h. Set CASACORE_ROOT if CasaCore is installed in a non-standard location.")
endif()

set(CASACORE_LIBRARIES "")
foreach(_casa_comp IN ITEMS casa_measures casa_tables casa_scimath casa_scimath_f casa_casa)
  string(TOUPPER "${_casa_comp}" _casa_var)
  if(_casacore_hint_roots)
    find_library(${_casa_var}_LIBRARY
      NAMES ${_casa_comp}
      HINTS ${_casacore_hint_roots}
      PATH_SUFFIXES lib lib64)
  else()
    find_library(${_casa_var}_LIBRARY
      NAMES ${_casa_comp}
      PATHS /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib /usr/local/lib
      NO_DEFAULT_PATH)
    if(NOT ${_casa_var}_LIBRARY)
      find_library(${_casa_var}_LIBRARY NAMES ${_casa_comp})
    endif()
  endif()
  if(NOT ${_casa_var}_LIBRARY)
    message(FATAL_ERROR "Could not find CasaCore library lib${_casa_comp}. Set CASACORE_ROOT if CasaCore is installed in a non-standard location.")
  endif()
  mark_as_advanced(${_casa_var}_LIBRARY)
  list(APPEND CASACORE_LIBRARIES "${${_casa_var}_LIBRARY}")
endforeach()

mark_as_advanced(CASACORE_INCLUDE_DIR)
set(CASACORE_FOUND TRUE)
message(STATUS "Using CasaCore headers at ${CASACORE_INCLUDE_DIR}")
