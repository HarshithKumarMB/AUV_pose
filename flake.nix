{
  description = "Smooth GP bathymetry mapping with HoloOcean";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      python = pkgs.python3;

      # HoloOcean Python client, built from the vendored source tree.
      holoocean = python.pkgs.buildPythonPackage {
        pname = "holoocean";
        version = "2.3.0";
        pyproject = true;
        src = ./HoloOcean-release/client;
        build-system = [ python.pkgs.setuptools ];
        dependencies = with python.pkgs; [
          posix-ipc
          numpy
          scipy
          matplotlib
        ];
        doCheck = false; # tests need the Unreal simulator binary
        pythonImportsCheck = [ "holoocean" ];
      };

      pythonEnv = python.withPackages (
        ps: with ps; [
          holoocean
          numpy
          scipy
          pandas
          matplotlib
          scikit-learn
          joblib
          lightgbm
          torch
          gpytorch
        ]
      );
    in
    {
      packages.${system} = {
        inherit holoocean;
        default = pythonEnv;
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = [ pythonEnv ];
      };

      formatter.${system} = pkgs.nixfmt-rfc-style;
    };
}
