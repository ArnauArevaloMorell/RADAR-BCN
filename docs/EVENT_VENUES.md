# Where each event venue is placed (venue rule)

**Rule, the same for every venue:** an event's host is the barri whose official polygon contains the venue. If no
polygon contains it, the host is the **nearest** barri, and we record the distance and why. Every other barri gets
a distance ring from the venue (≤ 1 km, 1–2.5, 2.5–5, > 5 km), so neighbours of the host are still measured.

Polygons: `data/public/barris.geojson` (Ajuntament de Barcelona / CartoBCN, CC BY 4.0). Distances are to the
polygon edge. Code: `events.venue_distances` (`host_basis` = `contains` or `nearest`); `nearest_host=False`
gives the strict reading (outside venues have no host) for a sensitivity run. Only two venues reach the "nearest"
branch today, and they do so for different reasons:

## Primavera Sound (and Cruïlla) · Parc del Fòrum → 70 el Besòs i el Maresme

- **The Ajuntament places the Fòrum there.** Barcelona's own listing gives the Parc del Fòrum as el Besòs i el
  Maresme (Sant Martí), Plaça del Fòrum 1. Plaça del Fòrum (approximate point 41.4106, 2.2214) is inside barri 70's
  polygon, and so is the Fòrum point in `events_bcn_2023_2025.csv` (41.4107, 2.2263).
- **The geometry agrees.** The festival point in the register (Fòrum esplanade) is **8 m** outside barri 70's
  polygon and 415 m from barri 69 (Diagonal Mar i el Front Marítim del Poblenou). 8 m is a boundary artefact: the
  esplanade is reclaimed coastal land on the Barcelona–Sant Adrià line, and the city polygons are generalised
  there. Any venue closer than 100 m (`EDGE_TOLERANCE_KM`) is treated this way, not as "outside Barcelona".
- **Why it must count.** Primavera Sound is one of the city's largest visitor events (international, multi-day,
  overnight stays) and is our sanity check: if the data cannot see Primavera in its host barri, they see no events.
  Leaving it without a host (the strict reading) would drop exactly the event most likely to show an effect.
- Barri 69 and Sant Adrià border the park. 69 enters the analysis in the ≤ 1 km ring and through mobility links;
  Sant Adrià is outside the Telefónica data.

## Fira Barcelona Gran Via (MWC, ISE, Alimentaria, Smart City, Sónar de Nit…) → 13 la Marina de Port

- **The venue is not in Barcelona.** Fira Gran Via is in L'Hospitalet de Llobregat (Av. Joan Carles I, 64). The
  Telefónica tables cover Barcelona's 73 barris only, so visitors *at* the venue are not observed at all. What
  Barcelona sees is visitors passing through, sleeping and spending in the city. The host here is a **gateway
  proxy**, not the venue, and is reported as such (`venue_status` = "outside Barcelona: … gateway host").
- **la Marina de Port is the nearest barri**: 0.45 km from the venue point, against 0.59 km for la Marina del
  Prat Vermell and more than 1.5 km for el Poble-sec.
- **It is the venue's Barcelona-side entrance.** Foc station (L10 Sud, Carrer del Foc × Passeig de la Zona
  Franca) has its own access to halls 6–8 of Fira Gran Via, and it lies inside la Marina de Port.
- **el Poble-sec was wrong for these rows.** It is the host of the *other* Fira site, Fira Montjuïc (Sónar de Dia,
  Automobile, Cómic, Saló de la Infància, Wine Week), which stays in el Poble-sec. The two sites had been merged.
- **Caveat to state in the report:** la Marina del Prat Vermell is also within 1 km, but it has fewer than 5,000
  residents and is never ranked (risk R9). Read the MWC host result as "the gateway barri", and rely on the city-wide
  and ring results for the event's real reach.

## Sources

- Ajuntament de Barcelona, Parc del Fòrum (el Besòs i el Maresme, Plaça del Fòrum 1):
  https://ajuntament.barcelona.cat/memoriademocratica/en/detail/el-parc-del-forum_99400118971 ·
  https://www.barcelona.cat/en/what-to-do-in-bcn/parks-and-gardens/parc-dels-auditoris-99400054557
- Fira Barcelona, Gran Via venue (L'Hospitalet): https://www.firabarcelona.com/en/gran-via/
- Foc station, access to Fira Gran Via halls 6–8: https://en.wikipedia.org/wiki/Foc_(Barcelona_Metro)
- Distances: `python -c "import events as EV; g=EV.load_geometry('data/public/barris.geojson'); print(EV.venue_distances(g, 41.3545, 2.1270).nsmallest(3, 'dist_km'))"`
