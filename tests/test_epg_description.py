"""Tests for movie_metadata.metadata.epg_description.

The fixtures mirror the recorder files found in the wild (measured against the
avior-dedup test-data corpus, 28 logs with an EPG block):

  old format, no description    -> channel/date, title, time range, Start
  old format, meta only         -> "Spielfilm Frankreich 2005 - Schwerpunkt: …"
  old format, meta + plot       -> meta line, plot paragraph(s)
  old format, plot + country    -> meta, plot, "Deutschland, 2012"
  type-1 device log             -> no EPG block at all
  .txt export                   -> Description= line, then metadata lines
"""

from movie_metadata.metadata import epg_description

OLD_NO_DESCRIPTION = (
    "3sat HD 09.04.2013\r\n"
    "\r\n"
    "Der Liebeswunsch\r\n"
    "20:15..21:45\r\n"
    "\r\n"
    "20:10:02 Start\r\n"
    "20:10:04 Video: 16:9 / 1280x720 @0,5 MB\r\n"
    "22:00:59 Stop\r\n"
    "\r\n"
    "Total Size 9363,0 MB (9817838164 Bytes)\r\n"
)

OLD_META_ONLY = (
    "arte HD 25.11.2010\r\n"
    "\r\n"
    "Charly\r\n"
    "00:15..01:45\r\n"
    "\r\n"
    "Spielfilm Frankreich 2005 - Schwerpunkt: ARTE FilmFestival\r\n"
    "\r\n"
    "00:10:02 Start\r\n"
    "01:54:59 Stop\r\n"
)

OLD_META_AND_PLOT = (
    "arte HD 08.04.2013\r\n"
    "\r\n"
    "Das Leben auf Erden\r\n"
    "00:20..01:45\r\n"
    "\r\n"
    "Spielfilm Mauretanien 1998 (La vie sur terre) - Schwerpunkt: ARTE wird 20\r\n"
    "Die wunderbare Geschichte einer Reise, bei der man nie weiß, was als "
    "Nächstes passieren wird.\r\n"
    "\r\n"
    "00:20:01 Start\r\n"
)

OLD_PLOT_AND_COUNTRY = (
    "Das Erste HD 26.12.2012\r\n"
    "\r\n"
    "Tsunami - Das Leben danach\r\n"
    "20:15..21:45\r\n"
    "\r\n"
    "Drama D/2012\r\n"
    "Thailand im Dezember 2004. Billi Cramer verliert durch den Tsunami ihren "
    "Mann und ihre beiden Söhne.\r\n"
    "Deutschland, 2012\r\n"
    "\r\n"
    "20:15:02 Start\r\n"
)

TYPE1_DEVICE_LOG = (
    "Das Erste HD (AC3,deu) 07.02.2015\r\n"
    "\r\n"
    "I:\\Recording\\Laconia - (Laconia) Spielfilm Deutschland 201_2015.ts\r\n"
    "\r\n"
    "Device: Digital Devices DVB-S/S2 Tuner 2 (2)\r\n"
    "\r\n"
    "20:14:48 / 00:00:00 (~ 0,00 MB) Start\r\n"
    "23:04:53 / 02:50:04 (~ 13399,60 MB) Stop\r\n"
)

TXT_EXPORT = (
    "Version=1.1\r\n"
    "Created=03.09.2022 21:36:27\r\n"
    "Channel=zdf_neo HD (AC3,deu)\r\n"
    "Title=... und dann kam Polly\r\n"
    "Info=\r\n"
    "Description=USA 2003|Risikoanalyst Reuben glaubt in Lisa die Frau fürs "
    "Leben gefunden zu haben.\r\n"
    "Charset=255\r\n"
    "Content=16\r\n"
    "MinimumAge=0\r\n"
    "TimerID={9FCDC311}\r\n"
)


class TestEpgDescription:
    def test_old_format_without_description(self):
        assert epg_description(OLD_NO_DESCRIPTION) == ""

    def test_old_format_meta_only(self):
        assert epg_description(OLD_META_ONLY) == (
            "Spielfilm Frankreich 2005 - Schwerpunkt: ARTE FilmFestival"
        )

    def test_old_format_meta_and_plot(self):
        result = epg_description(OLD_META_AND_PLOT)
        assert result.startswith("Spielfilm Mauretanien 1998")
        assert "Die wunderbare Geschichte einer Reise" in result
        assert "00:20:01" not in result

    def test_old_format_plot_and_trailing_country(self):
        result = epg_description(OLD_PLOT_AND_COUNTRY)
        assert result.startswith("Drama D/2012")
        assert "Thailand im Dezember 2004" in result
        assert result.endswith("Deutschland, 2012")

    def test_type1_device_log_has_no_epg_block(self):
        assert epg_description(TYPE1_DEVICE_LOG) == ""

    def test_txt_export_takes_only_the_description_line(self):
        result = epg_description(TXT_EXPORT)
        assert result.startswith("USA 2003|Risikoanalyst")
        # metadata lines after Description= must not leak into the plot
        assert "Charset" not in result
        assert "TimerID" not in result

    def test_casefolded_input_is_understood(self):
        # the move_transcoded rule pipeline works on casefolded text
        assert epg_description(TXT_EXPORT.casefold()).startswith("usa 2003|")
        assert epg_description(OLD_META_ONLY.casefold()).startswith("spielfilm frankreich")

    def test_empty_input(self):
        assert epg_description("") == ""
        assert epg_description(None) == ""
