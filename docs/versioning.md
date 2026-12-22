# Versioning

rm-lite uses [semantic versioning](https://semver.org) from 0.33.0. Until 1.0, a
minor release (0.33 to 0.34) can break the API. If your package depends on
rm-lite, pin one minor series:

```
rm-lite>=0.33,<0.34
```

Older releases used calendar versions, such as 2026.12.6. pip treats those as
newer, so `pip install -U rm-lite` will not move you off one. Use:

```
pip install "rm-lite>=0.33,<1"
```
