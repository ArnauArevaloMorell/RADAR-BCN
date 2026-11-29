Ei equip! Resum ràpid de com ha quedat RADAR·BCN (ja està tot a GitHub, branca main):

**Què és:** una previsió de multituds per als 73 barris. Abans de cada pic (Setmana Santa, estiu, Nadal i esdeveniments) diu quins barris estaran més plens que el seu dia normal, quant, i què fer (calm / vigilar / preparar / actuar), de 2 setmanes a 4 mesos vista. Tot va en un dashboard que porta el pitch a dins.

**Dades que hem fet servir:**
- Telefónica Smart Steps, turisme (gener 2023–agost 2025): visitants per barri i dia, segons origen (internacional, nacional, regional) i si fan nit o no. És la base de tot.
- Telefónica mobilitat diària (origen-destí): d'aquí traiem els residents (viatges entre barris).
- Padró 2023–25 (per comparar barris de mida diferent), límits dels barris, calendari de festius i registre d'esdeveniments amb la seva seu.
- IRIS (queixes): provat. Les queixes NO segueixen els pics, i això també és una conclusió (esperar queixes = reaccionar tard).
- Descartades: pisos turístics (HUT) i Airbnb, perquè no aportaven o calia demanar dades extra. També deixem fora 8 barris del nord amb talls al senyal mòbil.

**El model (v3, el que mana al dashboard):** per a cada barri i setmana compara amb l'any anterior amb el mateix dia de la setmana, totes les edicions prèvies de l'esdeveniment, com es van moure els barris veïns i els turistes internacionals. Una regressió (ridge) dona la pujada prevista i una calibració dona la probabilitat d'estar un +25% per sobre del dia normal. L'hem validat amb backtests: només amb les dades que hi havia en cada moment.

**Resultats:** si la ciutat reforça 10 barris dues setmanes abans de cada pic, RADAR arriba al 84% del millor possible (triat a posteriori), contra el 62% dels "barris de sempre" i el 20% a l'atzar. En punts calents (+25%) fa el 77%, contra el 27%. Les previsions de set. 2025 a ag. 2026 estan segellades amb una empremta (SHA-256), i Telefónica les pot puntuar amb dades que no hem vist mai.

**Com sabem si un esdeveniment causa més (o menys) gent:** per a cada barri comparem els dies de l'esdeveniment amb els mateixos dies de la setmana de les 2 setmanes d'abans i de després. Després repetim exactament el mateix càlcul en 60 "falsos esdeveniments", dies normals de la mateixa època. Si el dia real queda per sobre (o per sota) de gairebé tots els falsos, hi ha efecte. Les edicions es combinen (Fisher) i es controlen els falsos positius (com a molt 1 de cada 5). L'esdeveniment queda provat si puja el barri de la seu, o la zona on passa (les platges a Sant Joan, el recorregut a la Marató). Si la seu no puja, les pujades d'altres barris es marquen com a "no vinculades".

**Provats (12):** MWC +145% a la Marina de Port, Primavera Sound +139% al Besòs, Gràcia +75%, ISE +65%, Godó +24%, Sants +12%, tots sis amb el test fixat abans de veure cap resultat. Sis més amb tests afegits després (més permissius: fins a 1 de cada 5 barris llistats pot ser casualitat): Cruïlla, Sónar, Marató, Sant Jordi, Smart City i Sant Joan (turistes que fan nit, a les platges, la nit del 23 de juny).

**Residents:** on pugen els turistes també pugen els residents (correlació +0,46): els pics són compartits.

**Confidencial:** les dades de Telefónica no surten mai de l'ordinador. A GitHub i al dashboard només hi ha percentatges i rànquings.

Per obrir-lo: `python -m pipeline` i després obrir `outputs/real/dashboard/RADAR-BCN.html`.
