from __future__ import annotations

import os
import typing as t
from typing import TYPE_CHECKING, Any
from datetime import UTC, datetime
from collections import OrderedDict
from collections.abc import Mapping

import astropy
import astropy.units as u
import numpy as np
import pandas as pd
import yaml
from astropy.coordinates import GCRS, CartesianRepresentation, SkyCoord, get_body, solar_system_ephemeris
from astropy.io import fits
from astropy.io.fits import Header
from astropy.time import Time, TimeDelta
from astropy.wcs import WCS
from dateutil.parser import parse as parse_datetime
from sunpy.coordinates import HeliocentricEarthEcliptic, frames, get_earth, sun
from sunpy.coordinates.sun import _sun_north_angle_to_z
from sunpy.map import solar_angular_radius

from punchbowl.data.history import History
from punchbowl.data.wcs import calculate_celestial_wcs_from_helio, extract_crota_from_wcs, get_p_angle
from punchbowl.exceptions import MissingMetadataError

if TYPE_CHECKING:
    from punchbowl.data.punchcube import PUNCHCube

ValueType = int | str | float
_ROOT = os.path.abspath(os.path.dirname(__file__))
REQUIRED_HEADER_KEYWORDS = ["SIMPLE", "BITPIX", "NAXIS", "EXTEND"]
WCS_OMITTED_KEYWORDS = ["TIMESYS", "DATE-OBS", "DATE-BEG", "DATE-AVG", "DATE-END", "TELAPSE",
                        "RSUN_REF", "DSUN_OBS", "CRLN_OBS", "CRLT_OBS", "HGLN_OBS", "HGLT_OBS"]
# these keywords need to work around a bug in astropy <8.1
WCS_DISTORTION_SPECIAL_KEYWORDS = ["CPDIS1", "DP1.EXTVER", "DP1.NAXES", "DP1.AXIS.1", "DP1.AXIS.2",
                                   "CPDIS2", "DP2.EXTVER", "DP2.NAXES", "DP2.AXIS.1", "DP2.AXIS.2",
                                   "MJDREF","MJD-OBS", "MJD-BEG", "MJD-AVG", "MJD-END"]


def load_omniheader(path: str | None = None) -> pd.DataFrame:
    """Load full metadata specifications."""
    if path is None:
        path = os.path.join(_ROOT, "data", "omniheader.csv")
    return pd.read_csv(path, na_filter=False)


def load_level_spec(path: str) -> dict[str, t.Any]:
    """Load data product metadata specifications."""
    with open(path) as f:
        return yaml.safe_load(f)


def load_spacecraft_def(path: str | None = None) -> dict[str, t.Any]:
    """
    Load spacecraft metadata specifications.

    If path is None, then it loads a default from the package.
    """
    if path is None:
        path = os.path.join(_ROOT, "data", "spacecraft.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def construct_all_product_codes(level: str) -> list[str]:
    """Generate all data product codes."""
    level_path = os.path.join(_ROOT, "data", f"Level{level}.yaml")
    level_spec = load_level_spec(level_path)
    product_keys = list(level_spec["Products"].keys())
    if level in ["0", "H", "1", "2"]:
        crafts = {"1": "", "2": "", "3": "", "4": ""}.keys()
    if level in ["2", "3", "Q", "L"]:
        crafts = {"M": "", "N": ""}.keys()
    if level in ["Q", "L"]:
        crafts = {"M": "", "N": ""}.keys()

    return sorted({pc.replace("?", craft) for craft in crafts for pc in product_keys})


class MetaField:
    """The MetaField object describes a single field within the NormalizedMetadata object."""

    def __init__(
        self,
        keyword: str,
        comment: str,
        value: ValueType | None,
        datatype: t.Any,
        nullable: bool,
        mutable: bool,
        default: ValueType | None,
    ) -> None:
        """
        Create a MetaField.

        Parameters
        ----------
        keyword: str
            FITS keyword for this field
        comment: str
            FITS compliant comment for this field
        value : int, str, or float
            the value associated with this field
        datatype : int, str, or float type
            what type of data is expected for the value and default
        nullable : bool
            if true, the default will be used in the case of None for the value
        mutable : bool
            if false, the value can never be changed after creation
        default : int, str, or float
            the default value to use if value is None and nullable is True

        """
        if value is not None and not isinstance(value, datatype):
            msg = f"MetaField value and kind must match. Found kind={datatype} and value={type(value)}."
            raise TypeError(msg)
        if default is not None and not isinstance(default, datatype):
            msg = f"MetaField default and kind must match. Found kind={datatype} and default={type(default)}."
            raise TypeError(
                msg,
            )
        if len(keyword) > 8:
            msg = "Keywords must be 8 characters or shorter to comply with FITS"
            raise ValueError(msg)
        self._keyword = keyword
        self._comment = comment
        self._value = value
        self._datatype = datatype
        self.nullable = nullable
        self._mutable = mutable
        self._default = default

    @property
    def datatype(self) -> t.Any:
        """Get the data type."""
        return self._datatype

    @property
    def keyword(self) -> str:
        """Returns MetaField keyword."""
        return self._keyword

    @property
    def comment(self) -> str:
        """Returns MetaField comment."""
        return self._comment

    @property
    def value(self) -> ValueType:
        """Returns MetaField value if set, otherwise get the default. Raise an error if no default is available."""
        return self._value if self._value is not None else self.default

    @value.setter
    def value(self, value: ValueType) -> None:
        """Set value within MetaField object."""
        if not self._mutable:
            msg = "Cannot mutate this value because it is set to immutable."
            raise RuntimeError(msg)
        if self._type_matches(value, self._datatype) or value is None:
            self._value = value
        else:
            msg = f"Value of {self.keyword} was {type(value)} but must be {self._datatype}."
            raise TypeError(msg)
        self._value = value

    @property
    def default(self) -> ValueType:
        """Get the default value."""
        return self._default

    @default.setter
    def default(self, default: ValueType) -> None:
        if self._type_matches(default, self._datatype) or default is None:
            self._default = default
        else:
            msg = f"Value was {type(default)} but must be {self._datatype}."
            raise TypeError(msg)

    @staticmethod
    def _type_matches(value: ValueType, field_type: t.Any) -> bool:
        numpy_equivalents = {int: np.integer, float: np.floating}
        if (isinstance(value, field_type) or
                (field_type in numpy_equivalents and isinstance(value, numpy_equivalents[field_type]))):
            return True
        return field_type is float and isinstance(value, int)

    def __eq__(self, other: MetaField) -> bool:
        """Check equality."""
        if not isinstance(other, MetaField):
            msg = f"MetaFields can only be compared to their own type, found {type(other)}."
            raise TypeError(msg)
        return (
            self._keyword == other._keyword
            and self._comment == other._comment
            and self._value == other._value
            and self._datatype == other._datatype
            and self.nullable == other.nullable
            and self._mutable == other._mutable
            and self._default == other._default
        )

    def __int__(self) -> int:
        """Get an int."""
        if self.datatype is int:
            return int(self._value)
        raise TypeError(f"Cannot convert {self._datatype} to int.")

    def __float__(self) -> float:
        """Get a float."""
        if self.datatype is float or self.datatype is int:
            return float(self._value)
        raise TypeError(f"Cannot convert {self._datatype} to float.")

    def __str__(self) -> str:
        """Get a string."""
        return str(self._value)

    def __hash__(self) -> int:
        """Hash the field."""
        return (hash(self._keyword) + hash(self._comment) + hash(self._value)
                + hash(self._datatype) + hash(self.nullable) + hash(self._mutable) + hash(self._default))


class NormalizedMetadata(Mapping):
    """
    Represent Metadata consistently.

    The NormalizedMetadata object standardizes metadata and metadata access in the PUNCH pipeline. It does so by
    uniting the history and header fields while providing helpful accessors for commonly used formats of the metadata.

    Internally, the keys are always stored as FITS compliant upper-case strings. These are stored in sections.
    So the contents dictionary should have a key of a section title mapped to a dictionary of field keys mapped to
    MetaFields.
    """

    def __str__(self) -> str:
        """Return the header as a string."""
        return str(self.to_fits_header().tostring("\n"))

    def __len__(self) -> int:
        """Return number of entry cards in NormalizedMetadata object."""
        return sum([len(section) for section in self._contents.values()])

    def __init__(
            self,
            contents: t.OrderedDict[str, t.OrderedDict[str, MetaField]],
            history: History | None = None,
            provenance: list[str] | None = None,
            wcs_section_name: str = "World Coordinate System",
    ) -> None:
        """
        Create a Normalized Metadata. Also see `from_template` as that is often more helpful.

        Parameters
        ----------
        contents: OrderedDict[str, OrderedDict[str, MetaField]]
            contents of the meta information
        history: History
            history contents for this meta field
        provenance: list[str]
            list of files used in the generation of this product
        wcs_section_name: str
            the section title for the WCS section to specially fill

        """
        self._contents = contents
        self._history = history if history is not None else History()
        self._provenance = provenance if provenance is not None else []
        self._wcs_section_name = wcs_section_name

    def __hash__(self) -> int:
        """Hash a NormalizedMetadata object."""
        h = hash(self._history) + hash(self._wcs_section_name)
        for k in self.keys():
            h += hash(k) + hash(self.get(k))
        for p in self.provenance:
            h += hash(p)
        return h

    def keys(self) -> t.Iterable[str]:
        """Return FITS keys for collection."""
        return self.fits_keys

    def __iter__(self) -> t.Iterator[t.Any]:
        """Iterate."""
        return self._contents.__iter__()

    def __eq__(self, other: NormalizedMetadata) -> bool:
        """Check equality."""
        if not isinstance(other, NormalizedMetadata):
            msg = f"Can only check equality between two NormalizedMetadata, found {type(other)}."
            raise TypeError(msg)
        return self._contents == other._contents and self._history == other._history

    def to_fits_header(self, wcs: WCS | None = None, write_celestial_wcs: bool = True, # noqa: C901
                       celestial_wcs: WCS | None = None) -> Header:
        """
        Convert a constructed NormalizedMetdata object to an Astropy FITS compliant header object.

        Returns
        -------
        Header
            Astropy FITS compliant header object

        """
        hdr = fits.Header()
        for section in self._contents:
            if section != "FITS Required":
                hdr.append(
                    ("COMMENT", ("----- " + section + " ").ljust(72, "-")),
                    end=True,
                )
            # for normal sections
            for field in self._contents[section].values():
                if field.value is not None:
                    value = field.value
                elif field.value is None and field.nullable:
                    value = field.default
                else:
                    msg = f"Value is null for {field.keyword} and no default is allowed."
                    raise RuntimeError(msg)
                hdr.append(
                    (
                        field.keyword,
                        value,
                        field.comment,
                    ),
                    end=True,
                )

            # add the special WCS section
            if section == self._wcs_section_name and wcs is not None:
                if write_celestial_wcs and wcs.wcs.ctype[0].startswith("HP") and wcs.wcs.ctype[1].startswith("HP"):
                    if celestial_wcs is None:
                        celestial_wcs = calculate_celestial_wcs_from_helio(wcs, self.astropy_time, self.shape)
                    wcses = {"": wcs, "A": celestial_wcs}
                else:
                    wcses = {"": wcs}
                if self.product_level == "0":
                    hdr.insert("CROTA", ("COMMENT","Level 0 WCS approximated from spacecraft-reported state"))
                for key, this_wcs in wcses.items():
                    if key == this_wcs.wcs.alt:
                        # The key will be added by this_wcs.to_header(), so we don't need to duplicate it
                        key = "" # noqa: PLW2901
                   # NOTE: sliced WCSes don't even have the "has_distortion" attribute
                    if hasattr(this_wcs, "has_distortion") and this_wcs.has_distortion:
                        wcs_header = this_wcs.to_fits()[0].header
                        for required_key in REQUIRED_HEADER_KEYWORDS:
                            del wcs_header[required_key]
                    else:
                        wcs_header = this_wcs.to_header()
                    for card in wcs_header.cards:
                        if card[0] not in WCS_OMITTED_KEYWORDS:
                            # The distortion keywords are special and contain periods. We split on the period if they
                            # exist so that we can inject the A in the correct position.
                            # Example: card = ('CPDIS1', ...) => CPDIS1A
                            # Example: card = ('DP1.EXTVER', ...) => DP1A.EXTVER
                            # Example: card = ('DP1.AXIS.1', ...) => DP1A.AXIS.1
                            keyword_parts = card[0].split(".")

                            # Working around astropy issue https://github.com/astropy/astropy/issues/20441,
                            # which is expected to be fixed in version 8.1
                            if (card[0] in WCS_DISTORTION_SPECIAL_KEYWORDS and astropy.__version__ < "8.1" and
                                this_wcs.wcs.alt != " "):
                                if len(keyword_parts) == 1:
                                    new_keyword = keyword_parts[0] + this_wcs.wcs.alt
                                else:
                                    new_keyword = keyword_parts[0] + this_wcs.wcs.alt + "." + \
                                        ".".join(keyword_parts[1:])
                            else:
                                if len(keyword_parts) == 1:
                                    new_keyword = keyword_parts[0] + key
                                else:
                                    new_keyword = keyword_parts[0] + key + "." + \
                                        ".".join(keyword_parts[1:])

                            new_card = fits.Card(new_keyword, card[1], card[2])
                            new_card.verify("fix")
                            hdr.append(new_card, end=True)
                hdr["CROTA"] = (extract_crota_from_wcs(wcs)).to(u.deg).value

        # add the history section
        for entry in self.history:
            hdr["HISTORY"] = f"{entry.datetime: %Y-%m-%dT%H:%M:%S} => {entry.source} => {entry.comment}|"

        # fill in dynamic values
        if wcs is not None:
            geocentric = GCRS(obstime=self.astropy_time)
            p_angle = _sun_north_angle_to_z(geocentric)
            center_helio_coord = SkyCoord(
                wcs.wcs.crval[0] * u.deg,
                wcs.wcs.crval[1] * u.deg,
                frame=frames.Helioprojective,
                obstime=self.astropy_time,
                observer="earth",
            )
            hdr["RSUN_ARC"] = solar_angular_radius(center_helio_coord).value
            hdr["SOLAR_EP"] = p_angle.value
            hdr["CAR_ROT"] = float(sun.carrington_rotation_number(t=self.astropy_time))

        return hdr

    def delete_section(self, section_name: str) -> None:
        """
        Delete a section of NormalizedMetadata.

        Parameters
        ----------
        section_name : str
            the section to delete

        Returns
        -------
        None

        """
        if section_name in self._contents:
            del self._contents[section_name]
        else:
            msg = f"Section {section_name} was not found."
            raise MissingMetadataError(msg)


    @classmethod
    def from_fits_header(cls, h: Header) -> NormalizedMetadata:
        """
        Construct a normalized Metadata from a PUNCH FITS header.

        Parameters
        ----------
        h : Header
            a PUNCH FITS header from Astropy

        Returns
        -------
        NormalizedMetadata
            the corresponding NormalizedMetadata

        """
        if "TYPECODE" not in h:
            msg = "TYPECODE must a field of the header"
            raise MissingMetadataError(msg)
        if "OBSCODE" not in h:
            msg = "OBSCODE must be a field of the header"
            raise MissingMetadataError(msg)
        if "LEVEL" not in h:
            msg = "LEVEL must be a field of the header"
            raise MissingMetadataError(msg)

        type_code, obs_code, level = h["TYPECODE"], h["OBSCODE"], h["LEVEL"]

        m = NormalizedMetadata.load_template(type_code + obs_code, level)

        for k, v in h.items():
            if k not in ("COMMENT", "HISTORY", "") and k in m:
                m[k] = v
        m.history = History.from_fits_header(h)

        return m

    @staticmethod
    def _match_product_code_in_level_spec(product_code: str, level_spec: dict) -> dict:
        """
        Parse the specified product code and level specification to find a corresponding set.

        Parameters
        ----------
        product_code
            Specified data product code
        level_spec
            Data product level specifications, loaded from `load_level_spec`

        Returns
        -------
        Dict
            Product code specification parsed from file

        """
        if product_code in level_spec["Products"]:
            return level_spec["Products"][product_code]
        else:  # noqa: RET505, okay structure
            type_code = product_code[:-1]
            found_type_codes = {pc[:-1] for pc in level_spec["Products"]}
            if type_code in found_type_codes:
                return level_spec["Products"][type_code + "?"]
            else:  # noqa: RET505, okay structure
                msg = f"Product code {product_code} not found in level_spec"
                raise RuntimeError(msg)

    @staticmethod
    def _load_template_files(
        omniheader_path: str, level: str, level_spec_path: str, spacecraft: str, spacecraft_def_path: str,
    ) -> tuple[dict, dict, dict]:
        """
        Load template files from specified locations.

        Parameters
        ----------
        omniheader_path
            Path to full omniheader specifications
        level
            Specified data product level
        level_spec_path
            Path to data product level specifications
        spacecraft
            Specified spacecraft code
        spacecraft_def_path
            Path to spacecraft specifications

        Returns
        -------
        Tuple
            Header specification entries

        """
        omniheader = load_omniheader(omniheader_path)
        spacecraft_def = load_spacecraft_def(spacecraft_def_path)
        if spacecraft not in spacecraft_def:
            msg = f"Spacecraft {spacecraft} not in spacecraft_def."
            raise RuntimeError(msg)

        if level is not None and level_spec_path is not None:
            msg = "Only specify the level or level_spec_path, not both."
            raise RuntimeError(msg)
        elif level is not None:  # noqa: RET506, fine structure
            level_spec_path = os.path.join(_ROOT, "data", f"Level{level}.yaml")
            level_spec = load_level_spec(level_spec_path)
        elif level_spec_path is not None:
            level_spec = load_level_spec(level_spec_path)
        else:
            msg = "Either level or level_spec_path must be defined. Found None for both."
            raise RuntimeError(msg)
        return omniheader, level_spec, spacecraft_def

    @staticmethod
    def _determine_omits_and_overrides(  # noqa: C901
        level_spec: dict,  # , not too complex
        product_def: dict,
    ) -> tuple[list[str], dict[str, str]]:
        """
        Read level specifications and product definitions and determines keywords to omit or overwrite.

        Parameters
        ----------
        level_spec
            Data product level specifications
        product_def
            Data product specifications

        Returns
        -------
        Tuple
            Keywords and values to omit and override

        """
        this_kinds = product_def["kinds"]
        omits, overrides = [], {}
        for section in level_spec["Level"]:
            if level_spec["Level"][section] is not None:
                if "omits" in level_spec["Level"][section]:
                    omits += level_spec["Level"][section]["omits"]
                if "overrides" in level_spec["Level"][section]:
                    for key, value in level_spec["Level"][section]["overrides"].items():
                        overrides[key] = value

        for kind in this_kinds:
            if kind not in level_spec["Kinds"]:
                msg = f"{kind} not found in level_spec."
                raise RuntimeError(msg)
            if "omits" in level_spec["Kinds"][kind]:
                omits += level_spec["Kinds"][kind]["omits"]
            if "overrides" in level_spec["Kinds"][kind]:
                for key, value in level_spec["Kinds"][kind]["overrides"].items():
                    overrides[key] = value

        if "omits" in product_def:
            omits += product_def["omits"]

        if "overrides" in product_def:
            for key, value in product_def["overrides"].items():
                overrides[key] = value

        return omits, overrides

    @classmethod
    def load_template(  # noqa: C901
        cls,
        product_code: str,
        level: str | None = None,
        level_spec_path: str | None = None,
        omniheader_path: str | None = None,
        spacecraft_def_path: str | None = None,
    ) -> NormalizedMetadata:
        """
        Given data product specification, loads relevant template files and constructs a NormalizedMetadata object.

        Parameters
        ----------
        product_code
            Specified data product code, a three character code like PM1
        level
            Specified data product level
        level_spec_path
            Path to data product level specifications
        omniheader_path
            Path to full omniheader specifications
        spacecraft_def_path
            Path to spacecraft specifications

        Returns
        -------
        NormalizedMetadata
            Constructed NormalizedMetadata object from template specifications

        """
        # load all needed files
        spacecraft = product_code[-1]
        omniheader, level_spec, spacecraft_def = NormalizedMetadata._load_template_files(
            omniheader_path, level, level_spec_path, spacecraft, spacecraft_def_path,
        )

        product_def = NormalizedMetadata._match_product_code_in_level_spec(product_code, level_spec)
        omits, overrides = NormalizedMetadata._determine_omits_and_overrides(level_spec, product_def)

        # construct the items to fill
        contents, history = OrderedDict(), History()

        # figure out the sections
        section_rows = np.where(omniheader["TYPE"] == "section")[0]
        section_titles = omniheader["VALUE"].iloc[section_rows]
        section_ids = omniheader["SECTION"].iloc[section_rows]

        # parse each section
        dtypes = {"str": str, "int": int, "float": float}
        for section_id, section_title in zip(section_ids, section_titles, strict=False):
            if section_title in level_spec["Level"] and section_title not in omits:
                contents[section_title] = OrderedDict()
                for i in np.where(omniheader["SECTION"] == section_id)[0][1:]:
                    e = omniheader.iloc[i]
                    if e["KEYWORD"] not in omits:
                        datatype = dtypes[e["DATATYPE"]]
                        value, default = e["VALUE"], e["DEFAULT"]
                        if e["KEYWORD"] in overrides:
                            value = overrides[e["KEYWORD"]]
                        try:
                            if datatype is str:
                                value = datatype(value)
                                value = value.format(**spacecraft_def[spacecraft])
                            elif (datatype is int) or (datatype is float):
                                value = datatype(value) if value != "" else None
                        except ValueError as err:
                            msg = f"Value was of the wrong type to parse for {e['KEYWORD']}"
                            raise RuntimeError(msg) from err

                        try:
                            if datatype is str:
                                default = datatype(default)
                                default = default.format(**spacecraft_def[spacecraft])
                            elif (datatype is int) or (datatype is float):
                                default = datatype(default) if default != "" else None
                        except ValueError as err:
                            msg = f"Default was of the wrong type to parse for {e['KEYWORD']}"
                            raise RuntimeError(msg) from err

                        contents[section_title][e["KEYWORD"]] = MetaField(
                            e["KEYWORD"],
                            e["COMMENT"].format(**spacecraft_def[spacecraft]),
                            value,
                            datatype,
                            e["NULLABLE"],
                            e["MUTABLE"],
                            default,
                        )

        return cls(contents, history)

    @property
    def sections(self) -> list[str]:
        """Returns header sections."""
        return list(self._contents.keys())

    @property
    def fits_keys(self) -> list[str]:
        """Returns fits keys in header template."""

        def flatten(xss: list) -> list:
            return [x for xs in xss for x in xs]

        return flatten([list(self._contents[section_name].keys()) for section_name in self._contents])

    @property
    def history(self) -> History:
        """Returns header history."""
        return self._history

    @history.setter
    def history(self, history: History) -> None:
        self._history = history

    @property
    def provenance(self) -> list[str]:
        """Returns file provenance."""
        return self._provenance

    @provenance.setter
    def provenance(self, provenance: list[str]) -> None:
        """Set file provenance."""
        self._provenance = provenance

    @staticmethod
    def _validate_key_is_str(key: str) -> None:
        """
        Validate that the provided key is a valid header keyword string.

        Parameters
        ----------
        key
            Header key string

        Returns
        -------
        None

        """
        if not isinstance(key, str):
            msg = f"Keys for NormalizedMetadata must be strings. You provided {type(key)}."
            raise TypeError(msg)
        if len(key) > 8:
            msg = f"Keys must be <= 8 characters long, received {key}"
            raise ValueError(msg)

    def __setitem__(self, key: str, value: t.Any) -> None:
        """
        Set specified pair of keyword and value in the NormalizedMetadata object.

        Parameters
        ----------
        key
            Header key string
        value
            Header value

        Returns
        -------
        None

        """
        for section_name, section in self._contents.items():
            if key in section:
                self._contents[section_name][key.upper()].value = value
                return

        # reaching here means we haven't returned
        msg = f"MetaField with key={key} not found."
        raise RuntimeError(msg)

    def get(self, key: str | tuple[str, int], default: t.Any | None = None) -> t.Any:
        """Get a value given a key or use a default value."""
        try:
            out = self[key].value
        except KeyError:
            out = default
        return out

    def __getitem__(self, key: str | tuple[str, int]) -> t.Any:
        """
        Get specified keyword from NormalizedMetadata object.

        Parameters
        ----------
        key : str | tuple
            Header key string

        Returns
        -------
        t.Any
            Returned header value

        """
        if isinstance(key, tuple):
            key, _ = key
        self._validate_key_is_str(key)

        for section_name, section in self._contents.items():
            if key in section:
                return self._contents[section_name][key.upper()]

        # reaching here means we haven't returned
        msg = f"MetaField with key={key} not found."
        raise KeyError(msg)

    def __delitem__(self, key: str) -> None:
        """
        Delete specified keyword entry from the NormalizedMetadata object.

        Parameters
        ----------
        key
            Header key string

        Returns
        -------
        None

        """
        self._validate_key_is_str(key)
        for section_name, section in self._contents.items():
            if key in section:
                del self._contents[section_name][key.upper()]
                return

        # reaching here means we haven't returned
        msg = f"MetaField with key={key} not found."
        raise RuntimeError(msg)

    def __contains__(self, key: str) -> bool:
        """
        Determine if the specified keyword is contained within the NormalizedMetadata object.

        Parameters
        ----------
        key
            Header key string

        Returns
        -------
        Boolean
            Value indicating if the specified keyword is contained within the NormalizedMetadata object

        """
        return any(key in section for section in self._contents.values())

    @property
    def product_level(self) -> int:
        """Returns data product level if indicated in metadata."""
        if "LEVEL" not in self:
            msg = "LEVEL is missing from the metadata."
            raise MissingMetadataError(msg)
        return self["LEVEL"].value

    @property
    def datetime(self) -> datetime:
        """Returns a datetime representation of the 'DATE-OBS' header keyword if indicated in metadata."""
        if "DATE-OBS" not in self:
            msg = "DATE-OBS is missing from the metadata."
            raise MissingMetadataError(msg)
        return parse_datetime(self["DATE-OBS"].value).replace(tzinfo=UTC)

    @property
    def datebeg(self) -> datetime | None:
        """Return a datetime representation of the 'DATE-BEG' header keyword."""
        try:
            value = self["DATE-BEG"].value
        except KeyError as err:
            raise MissingMetadataError("DATE-BEG is missing from the metadata.") from err
        if not value:
            return None
        return parse_datetime(value).replace(tzinfo=UTC)

    @property
    def dateend(self) -> datetime | None:
        """Return a datetime representation of the 'DATE-END' header keyword."""
        try:
            value = self["DATE-END"].value
        except KeyError as err:
            raise MissingMetadataError("DATE-END is missing from the metadata.") from err
        if not value:
            return None
        return parse_datetime(value).replace(tzinfo=UTC)

    @property
    def shape(self) -> tuple:
        """Get the data shape in array order."""
        return tuple([self[f"NAXIS{i}"].value for i in range(self["NAXIS"].value, 0, -1)])

    @property
    def astropy_time(self) -> Time:
        """Get the date-obs as an astropy Time object."""
        return Time(self.datetime)

    @property
    def product_code(self) -> str:
        """"Retrieve the product code."""
        if "OBSCODE" not in self:
            msg = "OBSCODE is missing from the metadata."
            raise MissingMetadataError(msg)
        if "TYPECODE" not in self:
            msg = "TYPECODE is missing from the metadata."
            raise MissingMetadataError(msg)
        return self["TYPECODE"].value + self["OBSCODE"].value


def set_spacecraft_location_to_earth(input_data: PUNCHCube) -> PUNCHCube:
    """Update the spacecraft location metadata."""
    time_obs = input_data.meta.astropy_time

    # Geodetic
    input_data.meta["GEOD_LAT"] = 0.
    input_data.meta["GEOD_LON"] = 0.
    input_data.meta["GEOD_ALT"] = 0.
    # Geographic
    input_data.meta["GEOX_OBS"] = 0.
    input_data.meta["GEOY_OBS"] = 0.
    input_data.meta["GEOZ_OBS"] = 0.

    input_data.meta["GEOX_VOB"] = 0.
    input_data.meta["GEOY_VOB"] = 0.
    input_data.meta["GEOZ_VOB"] = 0.

    # Calculate Earth center from sunpy
    coord = get_earth(time_obs,include_velocity=True)
    coord.observer = "earth"

    # S/C Geocentric Solar Ecliptic
    input_data.meta["GSEX_OBS"] = coord.geocentricsolarecliptic.cartesian.x.to(u.m).value
    input_data.meta["GSEY_OBS"] = coord.geocentricsolarecliptic.cartesian.y.to(u.m).value
    input_data.meta["GSEZ_OBS"] = coord.geocentricsolarecliptic.cartesian.z.to(u.m).value

    input_data.meta["GSEX_VOB"] = coord.geocentricsolarecliptic.velocity.d_x.to(u.m/u.s).value
    input_data.meta["GSEY_VOB"] = coord.geocentricsolarecliptic.velocity.d_y.to(u.m/u.s).value
    input_data.meta["GSEZ_VOB"] = coord.geocentricsolarecliptic.velocity.d_z.to(u.m/u.s).value

    # S/C Geocentric Earth Equatorial
    input_data.meta["GEIX_OBS"] = coord.geocentricearthequatorial.cartesian.x.to(u.m).value
    input_data.meta["GEIY_OBS"] = coord.geocentricearthequatorial.cartesian.y.to(u.m).value
    input_data.meta["GEIZ_OBS"] = coord.geocentricearthequatorial.cartesian.z.to(u.m).value

    input_data.meta["GEIX_VOB"] = coord.geocentricearthequatorial.velocity.d_x.to(u.m/u.s).value
    input_data.meta["GEIY_VOB"] = coord.geocentricearthequatorial.velocity.d_y.to(u.m/u.s).value
    input_data.meta["GEIZ_VOB"] = coord.geocentricearthequatorial.velocity.d_z.to(u.m/u.s).value

    # S/C Heliographic Stonyhurst
    input_data.meta["HGLN_OBS"] = coord.heliographic_stonyhurst.lon.value
    input_data.meta["HGLT_OBS"] = coord.heliographic_stonyhurst.lat.value

    # S/C Heliographic Carrington
    input_data.meta["CRLN_OBS"] = coord.heliographic_carrington.lon.value
    input_data.meta["CRLT_OBS"] = coord.heliographic_carrington.lat.value

    input_data.meta["DSUN_OBS"] = sun.earth_distance(time_obs).to(u.m).value

    # S/C Heliocentric Earth Ecliptic
    input_data.meta["HEEX_OBS"] = coord.heliocentricearthecliptic.cartesian.x.to(u.m).value
    input_data.meta["HEEY_OBS"] = coord.heliocentricearthecliptic.cartesian.y.to(u.m).value
    input_data.meta["HEEZ_OBS"] = coord.heliocentricearthecliptic.cartesian.z.to(u.m).value

    # S/C Heliocentric Inertial
    input_data.meta["HCIX_OBS"] = coord.heliocentricinertial.cartesian.x.to(u.m).value
    input_data.meta["HCIY_OBS"] = coord.heliocentricinertial.cartesian.y.to(u.m).value
    input_data.meta["HCIZ_OBS"] = coord.heliocentricinertial.cartesian.z.to(u.m).value

    # S/C Heliocentric Earth Equatorial
    input_data.meta["HEQX_OBS"] = (coord.heliographic_stonyhurst.cartesian.x.value * u.AU).to(u.m).value
    input_data.meta["HEQY_OBS"] = (coord.heliographic_stonyhurst.cartesian.y.value * u.AU).to(u.m).value
    input_data.meta["HEQZ_OBS"] = (coord.heliographic_stonyhurst.cartesian.z.value * u.AU).to(u.m).value

    input_data.meta["SOLAR_EP"] = get_p_angle(time_obs).to(u.deg).value
    input_data.meta["CAR_ROT"] = float(sun.carrington_rotation_number(time_obs))

    # Manually set very small distances and speeds to 0
    cut_off_distance = 1.e-3 * u.m
    cut_off_speed = cut_off_distance / u.s
    for key in ["HEEX_OBS", "HEEY_OBS", "HEEZ_OBS",
                "HCIX_OBS", "HCIY_OBS", "HCIZ_OBS",
                "HEQX_OBS", "HEQY_OBS", "HEQZ_OBS",
                "GSEX_OBS", "GSEY_OBS", "GSEZ_OBS",
                "GEIX_OBS", "GEIY_OBS", "GEIZ_OBS"]:
        if np.abs(input_data.meta[key].value) < cut_off_distance.value:
            input_data.meta[key].value *= 0.
    for key in ["GSEX_VOB", "GSEY_VOB", "GSEZ_VOB",
                "GEIX_VOB", "GEIY_VOB", "GEIZ_VOB"]:
        if np.abs(input_data.meta[key].value) < cut_off_speed.value:
            input_data.meta[key].value *= 0.

    return input_data


DateLike = str | Header | Mapping[str, Any]
def check_moon_in_fov(time_obs_start: DateLike,
                        time_end: str | None = None,
                        resolution_minutes: int = 30,
                        fov_deg: float = 90.0,
                        wcs: WCS | None = None,
                        image_shape: tuple[int, int] | None = None,
                      ) -> tuple[list[datetime], list[float], float,
                            list[tuple[str, float]], list[float] | None,
                            list[float] | None, list[float] | None]:
    """
    Forecast the moon in PUNCH FOV in a given time range.

    It supports two modes:
        1) Single-time mode: pass a DATE-OBS (string or FITS header)
        2) Time-range mode: pass DATE-OBS as start time and `time_end`

    If `wcs` and `image_shape` are given then it also computes:
        1) angular distance of the Moon from the image center (deg)
        2) Moon center (x, y) pixel coordinates in image. If out of image,
        it returns -1.

    Parameters
    ----------
    time_obs_start : str | Header | Mapping[str, Any]
        Start time (or single observation time). If a header-like object is
                provided, DATE-OBS is extracted.
    time_end : str
        End time in ISO format (UTC). If None, single-time mode is used.
    resolution_minutes : int, optional
        Time cadence resolution in minutes, by default 30.
    fov_deg : float, optional
        Total field of view in degrees, by default 90.0.
    wcs : astropy.wcs.WCS | None
        WCS of the image.
    image_shape : (ny, nx) | None
        Image shape needed to define the image center pixel.

    Returns
    -------
    times : list[datetime]
        Sampled times in UTC.
    angle_sun_center : list[float]
        Moon-Sun angular separation at each sampled time (degrees).
    fov_half : float
        Half-angle of the field of view (degrees). It will be required
            mainly when plotting the angular distance.
    in_fov_times : list[(iso, angle)]
            Times where Moon-Sun separation <= fov_half.
    angles_image_center : list[float] | None
        Moon angular separation from image center (deg), if wcs provided.
    moon_xpix : list[float] | None
        Moon center x pixel coordinate (float).  If outside the image, -1.
    moon_ypix : list[float] | None
        Moon center y pixel coordinate (float).  If outside the image, -1.

    """
    date_obs_str = str(time_obs_start["DATE-OBS"]) if isinstance(time_obs_start, Mapping) else str(time_obs_start)

    if time_end is None:
        times = Time([date_obs_str])
    else:
        time_start = Time(time_obs_start)
        time_end = Time(time_end)
        dt = TimeDelta(resolution_minutes * 60, format="sec")
        times = time_start + dt * np.arange(int((time_end - time_start) / dt) + 1)
    angle_sun_center = []
    in_fov_times = []

    fov_half = fov_deg / 2

    # Image-plane outputs
    wcs = wcs.dropaxis(2) if wcs.pixel_n_dim == 3 else wcs
    do_image = (wcs is not None and image_shape is not None)
    angles_image_center: list[float] | None = [] if (wcs is not None and image_shape is not None) else None
    moon_xpix: list[float] | None = [] if (wcs is not None and image_shape is not None) else None
    moon_ypix: list[float] | None = [] if (wcs is not None and image_shape is not None) else None

    if (wcs is None) ^ (image_shape is None):
        raise ValueError("Provide both `wcs` and `image_shape` together, or neither.")

    if do_image:
        ny, nx = image_shape
        xc = (nx - 1) / 2.0
        yc = (ny - 1) / 2.0
        center_coord = wcs.pixel_to_world(xc, yc)

    with solar_system_ephemeris.set("builtin"):
        for t in times:
            sun = SkyCoord(CartesianRepresentation(0*u.km, 0*u.km, 0*u.km),
                           frame=HeliocentricEarthEcliptic(obstime=t))

            moon = get_body("moon", t).transform_to(HeliocentricEarthEcliptic(obstime=t))
            earth = get_body("earth", t).transform_to(HeliocentricEarthEcliptic(obstime=t))

            # Vectors from spacecraft to Moon and Sun
            v_moon = moon.cartesian - earth.cartesian
            v_sun = sun.cartesian - earth.cartesian

            # Unit vectors for angle calculation
            v_moon_unit = v_moon.get_xyz().value / np.linalg.norm(v_moon.get_xyz().value)
            v_sun_unit = v_sun.get_xyz().value / np.linalg.norm(v_sun.get_xyz().value)

            # Compute angle
            dot = np.dot(v_moon_unit, v_sun_unit)
            angle = np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))

            angle_sun_center.append(angle)

            if angle <= fov_half:
                in_fov_times.append((t.iso, angle))

            if do_image and wcs is not None:
                moon_icrs = get_body("moon", t)
                # SkyCoord seems to calculate the wrong pixel values if time (t) is included in the object
                # Manually selecting only the ra and dec values seems to circumvent this issue
                x_moon, y_moon = wcs.world_to_pixel_values(moon_icrs.ra.value, moon_icrs.dec.value)

                # Angular separation from image center
                ang_c = float(moon_icrs.transform_to(center_coord.frame).separation(center_coord).to_value(u.deg))
                angles_image_center.append(ang_c)

                if (np.isfinite(x_moon) and np.isfinite(y_moon)
                    and (0.0 <= x_moon < nx) and (0.0 <= y_moon < ny)):
                    moon_xpix.append(float(x_moon))
                    moon_ypix.append(float(y_moon))
                else:
                    moon_xpix.append(-1.0)
                    moon_ypix.append(-1.0)

    return (times.datetime, angle_sun_center, fov_half, in_fov_times,
            angles_image_center, moon_xpix, moon_ypix)
