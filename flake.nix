{
  description = "Modern Python development environment with uv";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/a7868a727837f3c09cee2ce0ca671c76b1589fed";
    flake-parts.url = "github:hercules-ci/flake-parts";
  };

  outputs =
    inputs@{ flake-parts, nixpkgs, ... }:
    flake-parts.lib.mkFlake { inherit inputs; } {
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];

      perSystem =
        { pkgs, system, ... }:
        {
          _module.args.pkgs = import nixpkgs {
            inherit system;
            config.allowUnfree = true;
          };
          devShells.default = pkgs.mkShell {
            name = "vec-db";
            nativeBuildInputs = with pkgs; [
              uv
            ];

            buildInputs = with pkgs; [
              stdenv.cc.cc
              zlib
            ];

            env = {
              QT_QPA_PLATFORM = "wayland";
              LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
                "/run/opengl-driver"
                pkgs.stdenv.cc.cc
              ];
              SSL_CERT_FILE = "/etc/ssl/certs/ca-certificates.crt";
            };
          };
        };
    };
}
