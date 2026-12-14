{
  description = "tensorust: CLI and Python SDK for Tensorust APIs (tensorust spend-audit: free AI/LLM bill audit)";

  inputs.nixpkgs.url = "https://flakehub.com/f/NixOS/nixpkgs/0.1";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
      version = (builtins.fromTOML (builtins.readFile ./pyproject.toml)).project.version;
    in
    {
      packages = forAllSystems (pkgs: rec {
        tensorust = pkgs.python3Packages.buildPythonApplication {
          pname = "tensorust";
          inherit version;
          pyproject = true;
          src = ./.;
          build-system = [ pkgs.python3Packages.hatchling ];
          pythonImportsCheck = [ "tensorust" ];
          meta = {
            description = "tensorust: CLI and Python SDK for Tensorust APIs (tensorust spend-audit: free AI/LLM bill audit)";
            homepage = "https://github.com/Mattbusel/tensorust-py";
            license = pkgs.lib.licenses.mit;
            mainProgram = "tensorust";
          };
        };
        default = tensorust;
      });
    };
}
